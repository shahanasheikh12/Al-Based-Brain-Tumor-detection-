import os
import pytest
import datetime
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.db.database import Base, get_db
from app.db.models import User
from app.auth.jwt_auth import create_access_token

# Temporary file-based SQLite database for auth testing
SQLALCHEMY_DATABASE_URL = "sqlite:///./test_auth_temp.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    """Initializes clean database tables for the auth module and disposes files at teardown."""
    if os.path.exists("./test_auth_temp.db"):
        try:
            os.remove("./test_auth_temp.db")
        except Exception:
            pass
            
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_auth_temp.db"):
            try:
                os.remove("./test_auth_temp.db")
            except Exception:
                pass

@pytest.fixture(scope="module")
def client(db_session):
    """Overrides DB dependency to point to the test session."""
    def override_get_db():
        try:
            yield db_session
        finally:
            pass
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()

# =========================================================================
# REGISTRATION TESTS
# =========================================================================

def test_register_user_success(client):
    """Verifies that a valid patient can sign up successfully."""
    payload = {
        "name": "Bob Patient",
        "email": "bob@patient.com",
        "password": "strong_password123",
        "role": "patient",
        "phone": "+15551234"
    }
    response = client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert data["email"] == "bob@patient.com"
    assert data["role"] == "patient"
    assert "id" in data

def test_register_user_duplicate_email(client):
    """Verifies that duplicate registration with the same email raises 400 Bad Request."""
    payload = {
        "name": "Another Bob",
        "email": "bob@patient.com",  # Already registered
        "password": "some_password",
        "role": "patient"
    }
    response = client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 400
    assert "already registered" in response.json()["detail"]

def test_register_user_invalid_role(client):
    """Verifies that a registration with an invalid role name is rejected."""
    payload = {
        "name": "Hacker User",
        "email": "hacker@domain.com",
        "password": "password",
        "role": "superadmin" # Invalid role
    }
    response = client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 422 # Pydantic schema validation rejection

# =========================================================================
# LOGIN TESTS
# =========================================================================

def test_login_success(client):
    """Verifies that logging in with valid credentials returns a valid JWT token."""
    payload = {
        "email": "bob@patient.com",
        "password": "strong_password123"
    }
    response = client.post("/api/v1/auth/login", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"

def test_login_invalid_credentials(client):
    """Verifies that logging in with incorrect password returns 400/401."""
    payload = {
        "email": "bob@patient.com",
        "password": "wrong_password"
    }
    response = client.post("/api/v1/auth/login", json=payload)
    assert response.status_code in [400, 401]
    assert "Incorrect email or password" in response.json()["detail"]

# =========================================================================
# JWT EXPIRY & TAMPERING TESTS
# =========================================================================

def test_expired_jwt_rejected(client):
    """Verifies that an expired JWT token is rejected with 401 Unauthorized."""
    import datetime
    from jose import jwt
    from app.config import JWT_SECRET_KEY, JWT_ALGORITHM

    # Build a token payload with exp already in the past
    past_expire = datetime.datetime.utcnow() - datetime.timedelta(hours=1)
    payload = {"sub": "1", "role": "patient", "exp": past_expire}
    expired_token = jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)

    headers = {"Authorization": f"Bearer {expired_token}"}
    response = client.get("/api/v1/auth/me", headers=headers)
    assert response.status_code == 401
    assert "Could not validate credentials" in response.json()["detail"]

def test_tampered_jwt_rejected(client):
    """Verifies that a signed token with tampered signature is rejected with 401."""
    token = create_access_token(data={"sub": "1", "role": "patient"})
    tampered_token = token + "xyz" # corrupt signature
    
    headers = {"Authorization": f"Bearer {tampered_token}"}
    response = client.get("/api/v1/auth/me", headers=headers)
    assert response.status_code == 401

# =========================================================================
# ROLE RETRIEVAL GUARD TESTS
# =========================================================================

def test_role_enforcement_guards(client, db_session):
    """Verifies that users cannot access routes restricted to other roles."""
    # 1. Create a Patient and a Doctor
    patient = User(name="Alice Patient", email="alice@patient.com", password_hash="hash", role="patient")
    doctor = User(name="Dr. House", email="house@doctor.com", password_hash="hash", role="doctor")
    db_session.add(patient)
    db_session.add(doctor)
    db_session.commit()
    db_session.refresh(patient)
    db_session.refresh(doctor)
    
    # 2. Sign tokens
    token_patient = create_access_token(data={"sub": str(patient.id), "role": "patient"})
    token_doctor = create_access_token(data={"sub": str(doctor.id), "role": "doctor"})
    
    headers_patient = {"Authorization": f"Bearer {token_patient}"}
    headers_doctor = {"Authorization": f"Bearer {token_doctor}"}
    
    # 3. Patient tries to access Doctor Queue (should get 403)
    patient_in_queue = client.get("/api/v1/doctor/queue", headers=headers_patient)
    assert patient_in_queue.status_code == 403
    
    # 4. Doctor accesses Doctor Queue (should get 200)
    doctor_in_queue = client.get("/api/v1/doctor/queue", headers=headers_doctor)
    assert doctor_in_queue.status_code == 200
