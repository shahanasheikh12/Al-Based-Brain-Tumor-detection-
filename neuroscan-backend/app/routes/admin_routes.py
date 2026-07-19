from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import func
from pydantic import BaseModel, Field

from app.db.database import get_db
from app.db.models import User, Prediction
from app.auth.roles import require_role

router = APIRouter(prefix="/admin", tags=["Admin"])

# Request payload schema for role updates
class RoleUpdate(BaseModel):
    role: str = Field(..., description="Target role name, must be 'patient', 'doctor', or 'admin'")

# =========================================================================
# ENDPOINT: List Users with Search and Filter
# =========================================================================
@router.get("/users")
def get_admin_users(
    q: str = None,
    role: str = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role("admin"))
):
    """
    Retrieves all registered users. Supports search matching on names/emails,
    and filtering by role type.
    
    Access Restricted: Administrators only.
    """
    query = db.query(User)
    
    if role:
        query = query.filter(User.role == role)
        
    if q:
        search_filter = f"%{q}%"
        query = query.filter(
            (User.name.ilike(search_filter)) | (User.email.ilike(search_filter))
        )
        
    users = query.order_by(User.created_at.desc()).all()
    return [
        {
            "id": u.id,
            "name": u.name,
            "email": u.email,
            "role": u.role,
            "phone": u.phone,
            "doctor_specialty": u.doctor_specialty,
            "created_at": u.created_at.isoformat()
        } for u in users
    ]

# =========================================================================
# ENDPOINT: Update User Role
# =========================================================================
@router.patch("/users/{id}")
def update_user_role(
    id: int,
    payload: RoleUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role("admin"))
):
    """
    Modifies the system role of a user.
    Prevents administrators from demoting their own credentials.
    
    Access Restricted: Administrators only.
    """
    role = payload.role.strip().lower()
    if role not in ["patient", "doctor", "admin"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid role name. Must be 'patient', 'doctor', or 'admin'."
        )
        
    user = db.query(User).filter(User.id == id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User with ID {id} not found."
        )
        
    # Prevent self-demotion safety check
    if user.id == current_user.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Demoting your own administrator credentials is not permitted."
        )
        
    user.role = role
    db.commit()
    db.refresh(user)
    
    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "role": user.role
    }

# =========================================================================
# ENDPOINT: Get Admin analytics data
# =========================================================================
@router.get("/analytics")
def get_admin_analytics(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role("admin"))
):
    """
    Aggregates global platform statistics.
    - User Counts: Grouped by role names.
    - Total Predictions: Overall scan diagnostics run.
    - Class Distribution: Scan counts grouped by predicted category.
    
    Access Restricted: Administrators only.
    """
    # 1. Total users count grouped by role names
    role_counts = db.query(
        User.role, func.count(User.id)
    ).group_by(
        User.role
    ).all()
    
    users_by_role = {role: count for role, count in role_counts}
    for r in ["patient", "doctor", "admin"]:
        users_by_role.setdefault(r, 0)
        
    # 2. Total platform predictions executed
    total_predictions = db.query(func.count(Prediction.id)).scalar() or 0
    
    # 3. Predictions distribution count grouped by predicted class
    class_counts = db.query(
        Prediction.predicted_class, func.count(Prediction.id)
    ).group_by(
        Prediction.predicted_class
    ).all()
    
    class_distribution = {cls: count for cls, count in class_counts}
    for cls in ["notumor", "glioma", "meningioma", "pituitary"]:
        class_distribution.setdefault(cls, 0)
        
    return {
        "users_by_role": users_by_role,
        "total_predictions": total_predictions,
        "class_distribution": class_distribution
    }
