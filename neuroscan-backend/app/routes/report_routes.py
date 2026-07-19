from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.db.models import User, Prediction, Report
from app.auth.roles import require_role
from app.services.pdf_service import generate_report

router = APIRouter(prefix="/reports", tags=["Reports"])

# =========================================================================
# ENDPOINT: Generate Clinical PDF Report
# =========================================================================
@router.post("/{prediction_id}/generate")
def generate_pdf_report(
    prediction_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role("doctor", "admin"))
):
    """
    Generates a professional clinical diagnostic report PDF for a prediction scan,
    commits metadata, and returns report attributes.
    
    Access Restricted: Doctors and Administrators only.
    """
    # 1. Fetch prediction record
    prediction = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not prediction:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record #{prediction_id} not found."
        )
        
    # 2. Fetch associated patient profile
    patient = db.query(User).filter(User.id == prediction.patient_id).first()
    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient user ID #{prediction.patient_id} not found."
        )
        
    try:
        # 3. Generate PDF file via reportlab service
        generate_report(prediction, patient, current_user)
        
        # 4. Construct servable relative URL path
        pdf_static_url = f"/files/reports/report_{prediction.id}.pdf"
        
        # 5. Insert or update Report metadata row in database
        report = Report(
            prediction_id=prediction.id,
            pdf_path=pdf_static_url,
            generated_by=current_user.id
        )
        db.add(report)
        db.commit()
        db.refresh(report)
        
        return {
            "id": report.id,
            "prediction_id": report.prediction_id,
            "pdf_path": report.pdf_path,
            "generated_by": report.generated_by,
            "generated_at": report.generated_at.isoformat()
        }
        
    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate clinical PDF report: {str(e)}"
        )

# =========================================================================
# ENDPOINT: Retrieve Report details and download URL
# =========================================================================
@router.get("/{report_id}")
def get_report_details(
    report_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role("patient", "doctor", "admin"))
):
    """
    Retrieves metadata and servable URL for a generated PDF report.
    Validates role permissions: only the target patient owner, clinical doctor, 
    or administrator is allowed to view.
    
    Access Restricted: Patient owner, doctors, or administrators only.
    """
    report = db.query(Report).filter(Report.id == report_id).first()
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Clinical report ID #{report_id} not found."
        )
        
    # Retrieve the prediction to verify owner boundaries
    prediction = db.query(Prediction).filter(Prediction.id == report.prediction_id).first()
    if not prediction:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Associated prediction metadata not found."
        )
        
    # Enforce role boundaries: Patients can only retrieve their own reports
    if current_user.role == "patient" and current_user.id != prediction.patient_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Patients can only retrieve their own diagnostic reports."
        )
        
    return {
        "id": report.id,
        "prediction_id": report.prediction_id,
        "pdf_path": report.pdf_path,
        "generated_by": report.generated_by,
        "generated_at": report.generated_at.isoformat()
    }
