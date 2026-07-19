import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import User, Prediction, Report
from app.auth.jwt_auth import get_current_user
from app.auth.roles import require_role
from app.services.storage_service import save_file
from app.services import db_service

from app.ai import classifier
from app.ai import segmentation
from app.ai import gradcam
from app.ai.preprocess import convert_dicom_to_png

router = APIRouter(prefix="/predictions", tags=["Predictions"])

# =========================================================================
# ENDPOINT: Upload Scan and Run Inference Pipeline
# =========================================================================
@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_prediction(
    file: UploadFile = File(...),
    patient_id: int = Form(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Accepts raw medical scan uploads (.png, .jpg, .jpeg, or .dcm DICOM slices).
    Validates file types, pre-processes, runs classification, segmentation, and Grad-CAM,
    saves visual output assets, and inserts prediction records in the database.
    
    Access Restricted: Patients or Doctors.
    """
    # 1. Access Control: Only patients and doctors can upload scans
    if current_user.role not in ["patient", "doctor"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Only patients and doctors are permitted to upload scans."
        )
        
    # Validate that target patient ID exists in the database
    patient = db.query(User).filter(User.id == patient_id, User.role == "patient").first()
    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target patient with ID {patient_id} does not exist."
        )

    # 2. File Format Validation
    filename = file.filename.lower()
    if not (filename.endswith(".png") or filename.endswith(".jpg") or filename.endswith(".jpeg") or filename.endswith(".dcm")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Please upload PNG, JPG, JPEG, or DICOM files."
        )
        
    # Read raw uploaded file bytes
    file_bytes = await file.read()
    
    # 3. Handle DICOM Conversion
    if filename.endswith(".dcm"):
        try:
            processed_png_bytes = convert_dicom_to_png(file_bytes)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to parse and process DICOM file format: {str(e)}"
            )
    else:
        processed_png_bytes = file_bytes
        
    # 4. Execute Classification Pipeline
    try:
        class_results = classifier.predict(processed_png_bytes)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"AI Classifier inference failed: {str(e)}"
        )
        
    # 5. Low Confidence Threshold Check
    confidence = class_results["confidence_score"]
    if confidence < 0.4:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model prediction confidence is extremely low (below 0.4). Flagged as uncertain."
        )
        
    # 6. Database Allocation: Reserve auto-increment ID using a shell insert
    prediction_data = {
        "patient_id": patient_id,
        "uploaded_by": current_user.id,
        "original_image_path": "placeholder",
        "predicted_class": class_results["predicted_class"],
        "confidence_score": confidence,
        "doctor_review_status": "pending"
    }
    prediction_record = db_service.create_prediction(db, prediction_data)
    prediction_id = prediction_record.id
    
    # 7. Write Original Image file to static storage
    original_url = save_file(processed_png_bytes, f"predictions/{prediction_id}", "original.png")
    
    # Decode array for image visualization pipelines
    img_bgr = cv2.imdecode(np.frombuffer(processed_png_bytes, np.uint8), cv2.IMREAD_COLOR)
    
    # 8. Execute Explainability Pipeline (Grad-CAM runs regardless of class)
    try:
        predicted_class_name = class_results["predicted_class"]
        predicted_class_idx = classifier.CLASS_NAMES.index(predicted_class_name)
        heatmap_bytes = gradcam.generate_heatmap(img_bgr, predicted_class_idx)
        heatmap_url = save_file(heatmap_bytes, f"predictions/{prediction_id}", "heatmap.png")
    except Exception as e:
        # Rollback temporary DB allocation on failure
        db.delete(prediction_record)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate Grad-CAM explainability heatmap: {str(e)}"
        )
        
    # 9. Execute Segmentation Pipeline (U-Net runs only if class is a tumor category)
    mask_overlay_url = None
    if predicted_class_name != "notumor":
        try:
            mask = segmentation.predict_mask(img_bgr)
            mask_overlay_bytes = segmentation.overlay_mask(img_bgr, mask)
            mask_overlay_url = save_file(mask_overlay_bytes, f"predictions/{prediction_id}", "mask_overlay.png")
        except Exception as e:
            # Rollback temporary DB allocation on failure
            db.delete(prediction_record)
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to run U-Net segmentation: {str(e)}"
            )
            
    # 10. Update DB row with completed file paths and URLs
    prediction_record.original_image_path = original_url
    prediction_record.heatmap_path = heatmap_url
    prediction_record.mask_overlay_path = mask_overlay_url
    
    db.commit()
    db.refresh(prediction_record)
    
    return prediction_record

# =========================================================================
# ENDPOINT: Retrieve Prediction details
# =========================================================================
@router.get("/{id}")
def get_prediction_detail(
    id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Retrieves the clinical metadata and visualization paths for a prediction.
    Access Guard: Patient owner, Doctor, or Admin roles only.
    """
    prediction = db_service.get_prediction(db, id)
    if not prediction:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record with ID {id} not found."
        )
        
    # Access Enforcement: Patient caller can only view their own prediction records
    if current_user.role == "patient" and prediction.patient_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Patients can only inspect their own prediction records."
        )
        
    # Fetch associated report to see if one has been generated
    report = db.query(Report).filter(Report.prediction_id == id).order_by(Report.generated_at.desc()).first()
    
    return {
        "id": prediction.id,
        "patient_id": prediction.patient_id,
        "uploaded_by": prediction.uploaded_by,
        "original_image_path": prediction.original_image_path,
        "mask_overlay_path": prediction.mask_overlay_path,
        "heatmap_path": prediction.heatmap_path,
        "predicted_class": prediction.predicted_class,
        "confidence_score": prediction.confidence_score,
        "doctor_review_status": prediction.doctor_review_status,
        "doctor_notes": prediction.doctor_notes,
        "created_at": prediction.created_at.isoformat(),
        "pdf_path": report.pdf_path if report else None
    }

# =========================================================================
# ENDPOINT: List Predictions for Patient
# =========================================================================
@router.get("/patient/{patient_id}")
def list_patient_predictions(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Retrieves prediction history records filtered by Patient ID.
    Access Guard: Patient owner, Doctor, or Admin roles only.
    """
    # Access Enforcement: Patient caller can only query their own history
    if current_user.role == "patient" and patient_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Patients can only list their own prediction records."
        )
        
    # Verify patient exists
    patient = db.query(User).filter(User.id == patient_id, User.role == "patient").first()
    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient with ID {patient_id} does not exist."
        )
        
    return db_service.list_predictions_for_patient(db, patient_id)

# =========================================================================
# ENDPOINT: Submit Clinical Review override
# =========================================================================
@router.patch("/{id}/review")
def review_prediction(
    id: int,
    status_update: str = Form(..., description="Review status, must be 'confirmed' or 'overridden'"),
    notes: str = Form(..., description="Radiologist diagnostic override comments"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role("doctor"))
):
    """
    Allows a doctor/radiologist to confirm or override the AI prediction.
    Access Guard: Doctor role only.
    """
    # Validation status parameters
    status_update = status_update.strip().lower()
    if status_update not in ["confirmed", "overridden"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid review status. Must be 'confirmed' or 'overridden'."
        )
        
    prediction = db_service.get_prediction(db, id)
    if not prediction:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record with ID {id} not found."
        )
        
    updated_prediction = db_service.update_prediction_review(db, id, status_update, notes)
    return updated_prediction
