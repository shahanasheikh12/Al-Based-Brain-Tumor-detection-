from sqlalchemy.orm import Session
from app.db.models import Prediction

def create_prediction(db: Session, data: dict) -> Prediction:
    """
    Inserts a new Prediction row in the database.
    
    Args:
        db: SQLAlchemy session.
        data: Dictionary of prediction fields.
        
    Returns:
        The created Prediction database record.
    """
    db_prediction = Prediction(
        patient_id=data.get("patient_id"),
        uploaded_by=data.get("uploaded_by"),
        original_image_path=data.get("original_image_path"),
        mask_overlay_path=data.get("mask_overlay_path"),
        heatmap_path=data.get("heatmap_path"),
        predicted_class=data.get("predicted_class"),
        confidence_score=data.get("confidence_score"),
        doctor_review_status=data.get("doctor_review_status", "pending"),
        doctor_notes=data.get("doctor_notes")
    )
    db.add(db_prediction)
    db.commit()
    db.refresh(db_prediction)
    return db_prediction

def get_prediction(db: Session, prediction_id: int) -> Prediction:
    """
    Retrieves a prediction record by its primary key ID.
    """
    return db.query(Prediction).filter(Prediction.id == prediction_id).first()

def list_predictions_for_patient(db: Session, patient_id: int) -> list[Prediction]:
    """
    Retrieves all prediction records submitted for a particular patient.
    """
    return db.query(Prediction).filter(Prediction.patient_id == patient_id).all()

def update_prediction_review(db: Session, prediction_id: int, status: str, notes: str) -> Prediction:
    """
    Updates the doctor review status ('confirmed' / 'overridden') and notes for a prediction.
    """
    db_prediction = get_prediction(db, prediction_id)
    if db_prediction:
        db_prediction.doctor_review_status = status
        db_prediction.doctor_notes = notes
        db.commit()
        db.refresh(db_prediction)
    return db_prediction
