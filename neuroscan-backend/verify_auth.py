import sys
import os

# Add backend directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# Set environment variables for testing before importing app modules
os.environ["DATABASE_URL"] = "sqlite:///./test_neuroscan.db"
os.environ["JWT_SECRET_KEY"] = "test_secret_key_1234567890_test_secret_key_123"

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.db.database import Base, get_db

# Set up clean test database
test_db_file = "./test_neuroscan.db"
if os.path.exists(test_db_file):
    try:
        os.remove(test_db_file)
    except Exception:
        pass

engine = create_engine("sqlite:///./test_neuroscan.db", connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create tables in test database
Base.metadata.create_all(bind=engine)

# Override get_db dependency
def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db

client = TestClient(app)

print("\n--- Running End-to-End Authentication Verification Suite ---")

try:
    # 1. Test Registration (Patient Role)
    print("\n[Test 1] Registering a new patient...")
    reg_payload = {
        "name": "Jane Doe",
        "email": "jane.doe@example.com",
        "password": "securepassword123",
        "role": "patient",
        "phone": "+1-555-1234"
    }
    response = client.post("/api/v1/auth/register", json=reg_payload)
    assert response.status_code == 201, f"Failed registration: {response.text}"
    user_data = response.json()
    assert user_data["name"] == "Jane Doe"
    assert user_data["email"] == "jane.doe@example.com"
    assert user_data["role"] == "patient"
    assert "password_hash" not in user_data, "Password hash was leaked in response!"
    print("[OK] Registration successful. Response payload matches and does not leak password hash.")

    # 2. Test Registration with Duplicate Email
    print("\n[Test 2] Attempting to register duplicate email...")
    response = client.post("/api/v1/auth/register", json=reg_payload)
    assert response.status_code == 400, f"Expected 400 bad request, got {response.status_code}"
    assert "already" in response.json()["detail"].lower()
    print("[OK] Registration validation works. Duplicate email registration rejected.")

    # 3. Test Invalid Role Registration
    print("\n[Test 3] Attempting registration with invalid role (admin)...")
    bad_payload = reg_payload.copy()
    bad_payload["email"] = "admin.fake@example.com"
    bad_payload["role"] = "admin"
    response = client.post("/api/v1/auth/register", json=bad_payload)
    assert response.status_code == 422, f"Expected 422 validation error for role, got {response.status_code}"
    print("[OK] Registration validation works. Admin role registration rejected via public API.")

    # 4. Test Login
    print("\n[Test 4] Logging in with credentials...")
    login_payload = {
        "email": "jane.doe@example.com",
        "password": "securepassword123"
    }
    response = client.post("/api/v1/auth/login", json=login_payload)
    assert response.status_code == 200, f"Failed login: {response.text}"
    token_data = response.json()
    assert "access_token" in token_data
    assert token_data["token_type"] == "bearer"
    token = token_data["access_token"]
    print("[OK] Login successful. Returned valid JWT bearer token.")

    # 5. Test GET /auth/me
    print("\n[Test 5] Fetching current user profile with token...")
    headers = {"Authorization": f"Bearer {token}"}
    response = client.get("/api/v1/auth/me", headers=headers)
    assert response.status_code == 200, f"Failed get profile: {response.text}"
    profile = response.json()
    assert profile["email"] == "jane.doe@example.com"
    assert profile["role"] == "patient"
    print("[OK] Fetch profile successful. Returned authentic profile data.")

    # 6. Test unauthorized access
    print("\n[Test 6] Attempting to access profile with invalid token...")
    bad_headers = {"Authorization": "Bearer invalid_token_xyz"}
    response = client.get("/api/v1/auth/me", headers=bad_headers)
    assert response.status_code == 401, f"Expected 401 unauthorized, got {response.status_code}"
    print("[OK] Auth guard works. Unauthorized requests are blocked.")

    # 7. Test doctor registration & specialty field
    print("\n[Test 7] Registering doctor with specialty...")
    doc_payload = {
        "name": "Dr. Smith",
        "email": "smith@hospital.org",
        "password": "doctorpassword123",
        "role": "doctor",
        "doctor_specialty": "Neuroradiology"
    }
    response = client.post("/api/v1/auth/register", json=doc_payload)
    assert response.status_code == 201, f"Failed doc registration: {response.text}"
    doc_data = response.json()
    assert doc_data["role"] == "doctor"
    assert doc_data["doctor_specialty"] == "Neuroradiology"
    print("[OK] Doctor registration successful. Specialty field recorded correctly.")

    print("\n==========================================")
    print("  ALL TESTS PASSED SUCCESSFULLY!  ")
    print("==========================================")
    
except Exception as e:
    print(f"\n[FAIL] TEST FAILURE: {e}")
    # Clean up test database
    if os.path.exists(test_db_file):
        try:
            os.remove(test_db_file)
        except Exception:
            pass
    sys.exit(1)

# Clean up test database
if os.path.exists(test_db_file):
    try:
        os.remove(test_db_file)
    except Exception:
        pass
