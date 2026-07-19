import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import UPLOAD_DIR
from app.routes.auth_routes import router as auth_router
from app.routes.prediction_routes import router as prediction_router
from app.routes.doctor_routes import router as doctor_router
from app.routes.admin_routes import router as admin_router
from app.routes.report_routes import router as report_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- STARTUP EVENT ---
    # 1. Ensure file upload storage folder exists
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    print(f"[OK] Upload directory verified/created at: {UPLOAD_DIR}")
    
    # 2. Pre-load/Warm up AI classification and Grad-CAM layers
    print("Pre-warming AI classification backbone (EfficientNetB0)...")
    try:
        from app.ai.gradcam import get_grad_model
        # This will trigger model file loading and layers mappings in memory
        get_grad_model()
        print("[SUCCESS] AI Classifier backbone loaded and warmed in memory.")
    except Exception as e:
        print(f"Warning: Could not warm up Classifier model during startup: {e}")
        
    # 3. Pre-load/Warm up AI U-Net segmentation layers
    print("Pre-warming AI U-Net segmentation model...")
    try:
        from app.ai import segmentation
        # Simply importing/accessing it triggers model loading
        if segmentation.model is not None:
            print("[SUCCESS] U-Net Segmentation model loaded and warmed in memory.")
    except Exception as e:
        print(f"Warning: Could not warm up U-Net model during startup: {e}")
        
    yield
    # --- SHUTDOWN EVENT ---
    pass

app = FastAPI(
    title="NeuroScan AI API",
    description="Clinical Decision Support Web App Backend for Brain Tumor Detection",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for local frontend requests.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure upload folder exists at import time before mounting static files
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Mount the upload directory to serve static assets (MRIs, heatmaps, mask overlays)
# TODO: In production deployment, wrap this route behind custom token verification middleware.
app.mount("/files", StaticFiles(directory=UPLOAD_DIR), name="files")

# Register routes
app.include_router(auth_router, prefix="/api/v1")
app.include_router(prediction_router, prefix="/api/v1")
app.include_router(doctor_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")
app.include_router(report_router, prefix="/api/v1")

@app.get("/")
def read_root():
    return {
        "status": "online",
        "service": "NeuroScan AI Backend",
        "api_version": "v1.0.0"
    }
