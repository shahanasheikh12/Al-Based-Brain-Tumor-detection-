import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, ForeignKey, CheckConstraint
from sqlalchemy.orm import relationship
from app.db.database import Base

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False)
    phone = Column(String(20), nullable=True)
    doctor_specialty = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    
    __table_args__ = (
        CheckConstraint("role IN ('patient', 'doctor', 'admin')", name="check_user_role"),
    )
    
    # Relationships
    predictions_as_patient = relationship("Prediction", foreign_keys="Prediction.patient_id", back_populates="patient")
    predictions_uploaded = relationship("Prediction", foreign_keys="Prediction.uploaded_by", back_populates="uploader")
    reports_generated = relationship("Report", foreign_keys="Report.generated_by", back_populates="generator")
    audit_logs = relationship("AuditLog", back_populates="actor")


class Prediction(Base):
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    uploaded_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    original_image_path = Column(String(500), nullable=False)
    mask_overlay_path = Column(String(500), nullable=True)
    heatmap_path = Column(String(500), nullable=True)
    predicted_class = Column(String(50), nullable=False)
    confidence_score = Column(Float, nullable=False)
    doctor_review_status = Column(String(20), default="pending", nullable=False)
    doctor_notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    
    # Relationships
    patient = relationship("User", foreign_keys=[patient_id], back_populates="predictions_as_patient")
    uploader = relationship("User", foreign_keys=[uploaded_by], back_populates="predictions_uploaded")
    reports = relationship("Report", back_populates="prediction", cascade="all, delete-orphan")


class Report(Base):
    __tablename__ = "reports"
    
    id = Column(Integer, primary_key=True, index=True)
    prediction_id = Column(Integer, ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False)
    pdf_path = Column(String(500), nullable=False)
    generated_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    generated_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    
    # Relationships
    prediction = relationship("Prediction", back_populates="reports")
    generator = relationship("User", foreign_keys=[generated_by], back_populates="reports_generated")


class AuditLog(Base):
    __tablename__ = "audit_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    actor_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    action = Column(String(500), nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    
    # Relationships
    actor = relationship("User", back_populates="audit_logs")
