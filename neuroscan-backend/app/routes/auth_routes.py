from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.db import models
from app.auth.jwt_auth import hash_password, verify_password, create_access_token, get_current_user
from pydantic import BaseModel, Field
from typing import Optional
import datetime

router = APIRouter(prefix="/auth", tags=["auth"])

class UserRegister(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=6)
    role: str = Field(..., pattern="^(patient|doctor)$")  # Patient/Doctor signup only; admin is manual
    phone: Optional[str] = None
    doctor_specialty: Optional[str] = None

class UserLogin(BaseModel):
    email: str
    password: str

class UserResponse(BaseModel):
    id: int
    name: str
    email: str
    role: str
    phone: Optional[str] = None
    doctor_specialty: Optional[str] = None
    created_at: datetime.datetime

    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str

@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register(user_data: UserRegister, db: Session = Depends(get_db)):
    # Verify if email is already taken
    db_user = db.query(models.User).filter(models.User.email == user_data.email).first()
    if db_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email is already registered."
        )
    
    # Hash password and create User
    pwd_hash = hash_password(user_data.password)
    new_user = models.User(
        name=user_data.name,
        email=user_data.email,
        password_hash=pwd_hash,
        role=user_data.role,
        phone=user_data.phone,
        doctor_specialty=user_data.doctor_specialty if user_data.role == "doctor" else None
    )
    
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    
    # Log registration in AuditLog
    try:
        log = models.AuditLog(actor_id=new_user.id, action="User registered")
        db.add(log)
        db.commit()
    except Exception:
        db.rollback()
        
    return new_user

@router.post("/login", response_model=Token)
def login(login_data: UserLogin, db: Session = Depends(get_db)):
    # Find user by email
    user = db.query(models.User).filter(models.User.email == login_data.email).first()
    if not user or not verify_password(login_data.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Generate JWT
    token_data = {"sub": str(user.id), "role": user.role}
    access_token = create_access_token(data=token_data)
    
    # Log login in AuditLog
    try:
        log = models.AuditLog(actor_id=user.id, action="User logged in")
        db.add(log)
        db.commit()
    except Exception:
        db.rollback()
        
    return {"access_token": access_token, "token_type": "bearer"}

@router.get("/me", response_model=UserResponse)
def get_me(current_user: models.User = Depends(get_current_user)):
    return current_user
