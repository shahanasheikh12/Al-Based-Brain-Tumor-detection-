# ─────────────────────────────────────────────────────────────────────────────
# NeuroScan AI – Backend Dockerfile
# Base: python:3.11-slim (recommended for TensorFlow 2.x on CPU inference)
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# System metadata
LABEL maintainer="NeuroScan AI Project"
LABEL description="FastAPI backend for brain MRI tumour classification, segmentation, and report generation."

# ── 1. System dependencies ───────────────────────────────────────────────────
# OpenCV requires libGL and libGLib; libgomp is needed by some TF operations.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── 2. Python environment ─────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    TF_FORCE_GPU_ALLOW_GROWTH=true \
    MALLOC_TRIM_THRESHOLD_=100000

WORKDIR /app

# Install Python dependencies first (layer-cached if requirements unchanged)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ── 3. Copy source code ───────────────────────────────────────────────────────
COPY . .

# ── 4. Create uploads directory (runtime mount point) ────────────────────────
RUN mkdir -p uploads/predictions uploads/reports

# ── 5. Expose application port ────────────────────────────────────────────────
# Port 8000
EXPOSE 8000

# ── 6. Entrypoint ─────────────────────────────────────────────────────────────
# Run Alembic migrations then start uvicorn.
# In production on Render/Railway the DATABASE_URL env var will be injected.
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
