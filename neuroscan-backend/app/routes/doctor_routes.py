from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import func
from app.db.database import get_db
from app.db.models import User, Prediction
from app.auth.roles import require_role

router = APIRouter(prefix="/doctor", tags=["Doctor"])

# =========================================================================
# ENDPOINT: Get Doctor pending review queue
# =========================================================================
@router.get("/queue")
def get_doctor_queue(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role("doctor"))
):
    """
    Retrieves all pending-review predictions, sorted chronologically.
    Performs a database join to fetch the associated patient's name.
    
    Access Restricted: Doctors only.
    """
    results = db.query(
        Prediction, User.name.label("patient_name")
    ).join(
        User, Prediction.patient_id == User.id
    ).filter(
        Prediction.doctor_review_status == "pending"
    ).order_by(
        Prediction.created_at.desc()
    ).all()

    queue = []
    for pred, patient_name in results:
        queue.append({
            "id": pred.id,
            "patient_id": pred.patient_id,
            "patient_name": patient_name,
            "predicted_class": pred.predicted_class,
            "confidence_score": pred.confidence_score,
            "original_image_path": pred.original_image_path,
            "mask_overlay_path": pred.mask_overlay_path,
            "heatmap_path": pred.heatmap_path,
            "created_at": pred.created_at.isoformat()
        })
    return queue

# =========================================================================
# ENDPOINT: Get Doctor analytics data
# =========================================================================
@router.get("/analytics")
def get_doctor_analytics(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role("doctor"))
):
    """
    Aggregates diagnostic statistics for radiologist charts.
    - Distribution: Prediction counts per predicted class.
    - Timeline Trend: Counts of predictions per day.
    
    Access Restricted: Doctors only.
    """
    # 1. Total counts grouped by classification labels
    class_counts = db.query(
        Prediction.predicted_class, func.count(Prediction.id)
    ).group_by(
        Prediction.predicted_class
    ).all()
    
    class_distribution = {cls: count for cls, count in class_counts}
    # Ensure all four primary scanner categories exist in the mapping
    for cls in ["notumor", "glioma", "meningioma", "pituitary"]:
        class_distribution.setdefault(cls, 0)
        
    # 2. Daily chronological prediction logs count
    trend_query = db.query(
        func.date(Prediction.created_at).label("day"),
        func.count(Prediction.id).label("count")
    ).group_by(
        func.date(Prediction.created_at)
    ).order_by(
        "day"
    ).all()
    
    trend = [{"date": str(day), "count": count} for day, count in trend_query]
    
    return {
        "class_distribution": class_distribution,
        "trend": trend
    }
