import os
import io
import pytest
import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.db.database import Base, get_db
from app.db.models import User, Prediction, Report
from app.auth.jwt_auth import create_access_token
from scratch.generate_dummy_dataset import generate_mock_mri

# Create a temporary file-based SQLite database to ensure table schema visibility across all test client connections
SQLALCHEMY_DATABASE_URL = "sqlite:///./test_temp.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    """Initializes database tables in the file-based DB, yields a session, and cleans up files at module exit."""
    # Pre-test cleanup
    if os.path.exists("./test_temp.db"):
        try:
            os.remove("./test_temp.db")
        except Exception:
            pass
            
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()  # Dispose engine connections so files are unlocked on Windows
        # Post-test cleanup
        if os.path.exists("./test_temp.db"):
            try:
                os.remove("./test_temp.db")
            except Exception:
                pass

@pytest.fixture(scope="module")
def client(db_session):
    """Overrides get_db dependency to point to the in-memory SQLite test database."""
    def override_get_db():
        try:
            yield db_session
        finally:
            pass
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()

@pytest.fixture(scope="module")
def auth_headers(db_session):
    """
    Creates clinical actor profiles (patient, doctor, and second patient)
    and returns authorization header authorization blocks.
    """
    # 1. Primary Patient
    patient = User(
        name="Alice Patient",
        email="alice@patient.com",
        password_hash="dummy_hash",
        role="patient"
    )
    # 2. Secondary Patient (for testing access boundaries)
    unauthorized_patient = User(
        name="Bob Patient",
        email="bob@patient.com",
        password_hash="dummy_hash",
        role="patient"
    )
    # 3. Clinical Doctor
    doctor = User(
        name="Dr. Gregory House",
        email="house@doctor.com",
        password_hash="dummy_hash",
        role="doctor",
        doctor_specialty="Diagnostic Radiology"
    )
    admin = User(
        name="System Admin",
        email="admin@neuroscan.org",
        password_hash="dummy_hash",
        role="admin"
    )
    
    db_session.add(patient)
    db_session.add(unauthorized_patient)
    db_session.add(doctor)
    db_session.add(admin)
    db_session.commit()
    db_session.refresh(patient)
    db_session.refresh(unauthorized_patient)
    db_session.refresh(doctor)
    db_session.refresh(admin)
    
    # Sign tokens with sub matching user primary keys
    token_patient = create_access_token(data={"sub": str(patient.id), "role": "patient"})
    token_unauth = create_access_token(data={"sub": str(unauthorized_patient.id), "role": "patient"})
    token_doctor = create_access_token(data={"sub": str(doctor.id), "role": "doctor"})
    token_admin = create_access_token(data={"sub": str(admin.id), "role": "admin"})
    
    return {
        "patient": {"Authorization": f"Bearer {token_patient}"},
        "unauth_patient": {"Authorization": f"Bearer {token_unauth}"},
        "doctor": {"Authorization": f"Bearer {token_doctor}"},
        "admin": {"Authorization": f"Bearer {token_admin}"},
        "patient_id": patient.id,
        "unauth_patient_id": unauthorized_patient.id,
        "doctor_id": doctor.id,
        "admin_id": admin.id
    }

# =========================================================================
# ROUTE TESTS
# =========================================================================

def test_upload_prediction_success(client, auth_headers, monkeypatch):
    """
    Verifies that a valid scan upload completes successfully, runs AI inference,
    saves all static visualization assets, and registers prediction metadata.
    """
    # Mock classifier.predict to return a high-confidence positive classification
    # This prevents untrained random weights (which predict uniform 0.25 probabilities) from triggering low confidence errors
    def mock_predict_high(image_bytes):
        return {
            "predicted_class": "glioma",
            "confidence_score": 0.85,
            "all_class_probabilities": {"notumor": 0.05, "glioma": 0.85, "meningioma": 0.05, "pituitary": 0.05}
        }
    monkeypatch.setattr("app.ai.classifier.predict", mock_predict_high)

    # 1. Generate mock MRI slice
    mock_mri, _ = generate_mock_mri(has_tumor=True)
    success, encoded = cv2.imencode('.png', mock_mri)
    assert success
    image_bytes = encoded.tobytes()
    
    # 2. Upload file
    files = {"file": ("mri_scan.png", io.BytesIO(image_bytes), "image/png")}
    data = {"patient_id": auth_headers["patient_id"]}
    
    response = client.post(
        "/api/v1/predictions/upload",
        headers=auth_headers["patient"],
        files=files,
        data=data
    )
    
    assert response.status_code == 201
    resp_json = response.json()
    
    # Verify response schema fields
    assert "id" in resp_json
    assert resp_json["patient_id"] == auth_headers["patient_id"]
    assert resp_json["predicted_class"] in ["glioma", "meningioma", "pituitary"]
    assert resp_json["confidence_score"] >= 0.4
    assert resp_json["original_image_path"].startswith("/files/")
    assert resp_json["heatmap_path"].startswith("/files/")
    assert resp_json["mask_overlay_path"].startswith("/files/")
    
    # 3. Assert that files are statically servable via client
    original_check = client.get(resp_json["original_image_path"])
    assert original_check.status_code == 200
    assert original_check.headers["content-type"] == "image/png"
    
    heatmap_check = client.get(resp_json["heatmap_path"])
    assert heatmap_check.status_code == 200
    
    mask_check = client.get(resp_json["mask_overlay_path"])
    assert mask_check.status_code == 200

def test_upload_prediction_low_confidence(client, auth_headers, monkeypatch):
    """
    Verifies that scans returning low prediction confidence (< 0.4) are rejected
    with a 400 Bad Request error and flagged as uncertain.
    """
    # Patch classifier.predict to return low confidence
    def mock_predict(image_bytes):
        return {
            "predicted_class": "notumor",
            "confidence_score": 0.22,
            "all_class_probabilities": {"notumor": 0.22, "glioma": 0.26, "meningioma": 0.26, "pituitary": 0.26}
        }
    monkeypatch.setattr("app.ai.classifier.predict", mock_predict)
    
    # Generate mock scan
    mock_mri, _ = generate_mock_mri(has_tumor=False)
    success, encoded = cv2.imencode('.png', mock_mri)
    assert success
    image_bytes = encoded.tobytes()
    
    files = {"file": ("mri_scan.png", io.BytesIO(image_bytes), "image/png")}
    data = {"patient_id": auth_headers["patient_id"]}
    
    response = client.post(
        "/api/v1/predictions/upload",
        headers=auth_headers["patient"],
        files=files,
        data=data
    )
    
    assert response.status_code == 400
    assert "confidence is extremely low" in response.json()["detail"]

def test_get_prediction_access_control(client, auth_headers, db_session):
    """
    Verifies role access policies for retrieving prediction records.
    - Owner can retrieve.
    - Doctor can retrieve.
    - Non-owner patient is blocked.
    """
    # 1. Fetch prediction record ID from DB
    prediction = db_session.query(Prediction).filter(Prediction.patient_id == auth_headers["patient_id"]).first()
    assert prediction is not None
    pred_id = prediction.id
    
    # 2. Patient Owner access check (Success)
    owner_resp = client.get(f"/api/v1/predictions/{pred_id}", headers=auth_headers["patient"])
    assert owner_resp.status_code == 200
    assert owner_resp.json()["id"] == pred_id
    
    # 3. Doctor access check (Success)
    doctor_resp = client.get(f"/api/v1/predictions/{pred_id}", headers=auth_headers["doctor"])
    assert doctor_resp.status_code == 200
    
    # 4. Unauthorized patient access check (Forbidden)
    unauth_resp = client.get(f"/api/v1/predictions/{pred_id}", headers=auth_headers["unauth_patient"])
    assert unauth_resp.status_code == 403

def test_doctor_review_override(client, auth_headers, db_session):
    """
    Verifies that a clinical doctor can submit a diagnostic override review
    and the update is committed properly in the database.
    """
    prediction = db_session.query(Prediction).filter(Prediction.patient_id == auth_headers["patient_id"]).first()
    assert prediction is not None
    pred_id = prediction.id
    
    # 1. Attempt review override as doctor (Success)
    review_data = {
        "status_update": "overridden",
        "notes": "Override: AI suggested pituitary tumor but scan review indicates glioma tissue characteristics."
    }
    
    response = client.patch(
        f"/api/v1/predictions/{pred_id}/review",
        headers=auth_headers["doctor"],
        data=review_data
    )
    
    assert response.status_code == 200
    updated_json = response.json()
    assert updated_json["doctor_review_status"] == "overridden"
    assert " pituitary tumor" in updated_json["doctor_notes"]
    
    # Verify DB commit state
    db_record = db_session.query(Prediction).filter(Prediction.id == pred_id).first()
    assert db_record.doctor_review_status == "overridden"
    
    # 2. Attempt review override as patient (Forbidden)
    forbidden_resp = client.patch(
        f"/api/v1/predictions/{pred_id}/review",
        headers=auth_headers["patient"],
        data=review_data
    )
    assert forbidden_resp.status_code == 403

# =========================================================================
# CLINICAL QUEUE & ADMIN PANEL TESTS (PHASE 6)
# =========================================================================

def test_get_doctor_queue(client, auth_headers):
    # Verify doctor can retrieve queue
    resp = client.get("/api/v1/doctor/queue", headers=auth_headers["doctor"])
    assert resp.status_code == 200
    queue = resp.json()
    assert isinstance(queue, list)
    # Verify patient gets 403 Forbidden
    forb = client.get("/api/v1/doctor/queue", headers=auth_headers["patient"])
    assert forb.status_code == 403

def test_get_doctor_analytics(client, auth_headers):
    # Verify doctor can retrieve analytics
    resp = client.get("/api/v1/doctor/analytics", headers=auth_headers["doctor"])
    assert resp.status_code == 200
    data = resp.json()
    assert "class_distribution" in data
    assert "trend" in data

def test_admin_get_users(client, auth_headers):
    # Verify admin can retrieve users
    resp = client.get("/api/v1/admin/users", headers=auth_headers["admin"])
    assert resp.status_code == 200
    users = resp.json()
    assert len(users) >= 4  # patient, unauth_patient, doctor, admin
    
    # Verify search query parameter works
    resp_search = client.get("/api/v1/admin/users?q=Gregory", headers=auth_headers["admin"])
    assert resp_search.status_code == 200
    assert len(resp_search.json()) == 1
    assert resp_search.json()[0]["name"] == "Dr. Gregory House"
    
    # Verify doctor gets 403 Forbidden
    forb = client.get("/api/v1/admin/users", headers=auth_headers["doctor"])
    assert forb.status_code == 403

def test_admin_update_user_role(client, auth_headers, db_session):
    patient_id = auth_headers["patient_id"]
    
    # Verify role patch works
    resp = client.patch(
        f"/api/v1/admin/users/{patient_id}",
        headers=auth_headers["admin"],
        json={"role": "doctor"}
    )
    assert resp.status_code == 200
    assert resp.json()["role"] == "doctor"
    
    # Verify role was updated in DB
    db_user = db_session.query(User).filter(User.id == patient_id).first()
    assert db_user.role == "doctor"
    
    # Verify doctor role cannot update roles
    forb = client.patch(
        f"/api/v1/admin/users/{patient_id}",
        headers=auth_headers["doctor"],
        json={"role": "patient"}
    )
    assert forb.status_code == 403
    
    # Verify cannot demote self
    self_demote = client.patch(
        f"/api/v1/admin/users/{auth_headers['admin_id']}",
        headers=auth_headers["admin"],
        json={"role": "patient"}
    )
    assert self_demote.status_code == 400

    # Revert Alice's role back to patient to ensure clean test state isolation
    db_user.role = "patient"
    db_session.commit()

def test_admin_analytics(client, auth_headers):
    # Verify admin can get analytics
    resp = client.get("/api/v1/admin/analytics", headers=auth_headers["admin"])
    assert resp.status_code == 200
    data = resp.json()
    assert "users_by_role" in data
    assert "total_predictions" in data
    assert "class_distribution" in data

def test_generate_pdf_report(client, auth_headers, db_session):
    # Retrieve a prediction record ID
    prediction = db_session.query(Prediction).filter(Prediction.patient_id == auth_headers["patient_id"]).first()
    assert prediction is not None
    pred_id = prediction.id
    
    # 1. Attempt generation as doctor (Success)
    resp = client.post(f"/api/v1/reports/{pred_id}/generate", headers=auth_headers["doctor"])
    assert resp.status_code == 200
    report_data = resp.json()
    assert report_data["prediction_id"] == pred_id
    assert "report_" in report_data["pdf_path"]
    
    # Verify DB commit state
    report_id = report_data["id"]
    db_report = db_session.query(Report).filter(Report.id == report_id).first()
    assert db_report is not None
    assert db_report.pdf_path == report_data["pdf_path"]
    
    # 2. Attempt retrieve report detail as patient owner (Success)
    get_resp = client.get(f"/api/v1/reports/{report_id}", headers=auth_headers["patient"])
    assert get_resp.status_code == 200
    assert get_resp.json()["pdf_path"] == report_data["pdf_path"]
    
    # 3. Attempt retrieve report detail as unauthorized patient (Forbidden)
    forb_get = client.get(f"/api/v1/reports/{report_id}", headers=auth_headers["unauth_patient"])
    assert forb_get.status_code == 403
    
    # 4. Attempt generate report as patient (Forbidden)
    forb_gen = client.post(f"/api/v1/reports/{pred_id}/generate", headers=auth_headers["patient"])
    assert forb_gen.status_code == 403
