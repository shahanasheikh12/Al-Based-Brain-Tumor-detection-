# Live Link - https://chic-cucurucho-16cb54.netlify.app/

# NeuroScan AI 🧠

> **Clinical Decision Support Platform for Brain MRI Tumour Analysis**
>
> NeuroScan AI is an end-to-end diagnostic-assistance system that classifies brain MRI scans into four categories (No Tumour, Glioma, Meningioma, Pituitary), overlays a U-Net segmentation contour, produces a Grad-CAM explainability heatmap, and generates a clinical PDF report — all accessible through a role-gated web interface for patients, radiologists, and administrators.
>
> ⚠️ **Disclaimer**: This system is a research prototype intended as a clinical decision-support aid only. It has **not** been clinically validated and must not be used as a standalone diagnostic tool. All predictions must be reviewed by a licensed radiologist before being acted upon.

---

## Table of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Repository Structure](#repository-structure)
4. [Prerequisites](#prerequisites)
5. [Environment Variables](#environment-variables)
6. [Local Development (Without Docker)](#local-development-without-docker)
7. [Local Development (With Docker Compose)](#local-development-with-docker-compose)
8. [Database Migrations (Alembic)](#database-migrations-alembic)
9. [Running Tests & Coverage Report](#running-tests--coverage-report)
10. [Retraining the AI Models](#retraining-the-ai-models)
11. [API Reference](#api-reference)
12. [Frontend Deployment (Netlify / Vercel)](#frontend-deployment-netlify--vercel)
13. [Backend Deployment (Render)](#backend-deployment-render)

---

## Features

| Feature | Technology |
|---|---|
| Brain MRI tumour classification (4 classes) | TensorFlow / EfficientNetB0 |
| Tumour boundary segmentation | U-Net (Conv2D / Conv2DTranspose) |
| Explainability heatmaps | Grad-CAM (GradientTape) |
| DICOM file parsing & conversion | pydicom |
| Role-based access control | JWT (python-jose) + bcrypt |
| Clinical PDF report generation | ReportLab |
| Multi-role dashboards | Vanilla HTML/CSS/JS |
| REST API | FastAPI + SQLAlchemy |

---

## Architecture

```mermaid
graph TD
    Browser["Browser\nPatient / Doctor / Admin"] -->|HTTPS| FE["neuroscan-frontend\nHTML + CSS + ES Modules"]
    FE -->|REST / JSON| API["FastAPI\nneuroscan-backend"]

    API --> Auth["JWT Auth\n+ Role Guards"]
    API --> AIEngine["AI Engine"]
    API --> DB[("PostgreSQL\nor SQLite")]
    API --> FS["Local Filesystem\n/uploads/ (static)"]

    subgraph AIEngine["AI Pipeline"]
        Pre["preprocess.py\nDenoise / DICOM decode"]
        Pre --> Cls["classifier.py\nEfficientNetB0"]
        Pre --> Seg["segmentation.py\nU-Net"]
        Pre --> GC["gradcam.py\nGrad-CAM overlay"]
    end

    Cls --> DB
    Seg --> FS
    GC --> FS
    DB --> PDF["pdf_service.py\nReportLab PDF"]
    PDF --> FS
```

---

## Repository Structure

```
Brain-Tumer-Detection/
├── neuroscan-backend/          # FastAPI application
│   ├── app/
│   │   ├── ai/                 # Classifier, segmentation, Grad-CAM, preprocessing
│   │   │   ├── models/         # Trained .h5 weights (not in git – see Retraining)
│   │   │   └── training/       # Standalone training scripts
│   │   ├── auth/               # JWT issue / verification / role guards
│   │   ├── db/                 # SQLAlchemy models & session management
│   │   ├── routes/             # FastAPI routers (auth, predictions, doctor, admin, reports)
│   │   └── services/           # Storage, DB CRUD, PDF generation
│   ├── alembic/                # Database migration scripts
│   ├── tests/                  # pytest test suites
│   ├── Dockerfile
│   └── requirements.txt
├── neuroscan-frontend/         # Pure HTML/CSS/JS single-page dashboards
│   ├── css/
│   ├── js/
│   ├── index.html
│   ├── login.html / signup.html
│   ├── upload.html
│   ├── report.html
│   ├── patient-dashboard.html
│   ├── doctor-dashboard.html
│   └── admin-dashboard.html
├── docker-compose.yml          # One-command local stack
├── render.yaml                 # Render.com IaC deployment
├── .env.example                # Required environment variables template
└── docs/
    └── ETHICS.md
```

---

## Prerequisites

| Tool | Minimum Version | Purpose |
|---|---|---|
| Python | 3.11 | Backend runtime |
| pip | 23+ | Package management |
| Node / npm | — | Not required (no build step) |
| Docker + Docker Compose | 24+ | Optional containerised dev |
| PostgreSQL | 15 | Production database |

---

## Environment Variables

Copy `.env.example` to `.env` inside `neuroscan-backend/` and fill in values:

| Variable | Required | Description |
|---|---|---|
| `DATABASE_URL` | ✅ | SQLAlchemy DB URL (`sqlite:///./...` or `postgresql://...`) |
| `JWT_SECRET_KEY` | ✅ | Random 32-char string for JWT signing |
| `JWT_ALGORITHM` | ✅ | `HS256` (default) |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | ✅ | Token lifetime in minutes |
| `UPLOAD_DIR` | ✅ | Local path for uploaded files (e.g. `uploads`) |
| `ALLOWED_ORIGINS` | ✅ | Comma-separated CORS-allowed origins |

Generate a secure `JWT_SECRET_KEY`:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

---

## Local Development (Without Docker)

### 1. Clone the repository
```bash
git clone https://github.com/your-username/neuroscan-ai.git
cd neuroscan-ai
```

### 2. Set up the backend
```bash
cd neuroscan-backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment
```bash
cp ../.env.example .env
# Edit .env with your values (DATABASE_URL, JWT_SECRET_KEY, etc.)
```

### 4. Run Alembic migrations
```bash
alembic upgrade head
```

### 5. Start the backend
```bash
uvicorn app.main:app --reload --port 8000
```

### 6. Serve the frontend
Open `neuroscan-frontend/index.html` in a browser, or use a simple static server:
```bash
cd ../neuroscan-frontend
python -m http.server 5500
```
Then visit **http://localhost:5500**.

---

## Local Development (With Docker Compose)

The compose file spins up **PostgreSQL 15** and the **FastAPI backend** together:

```bash
# From the repository root
docker compose up --build
```

Services:
- **Backend**: http://localhost:8000 — API and Swagger docs at `/docs`
- **PostgreSQL**: localhost:5432

Alembic migrations run automatically on container startup.

To serve the frontend, open `neuroscan-frontend/index.html` directly in a browser or use a local HTTP server pointed at the `neuroscan-frontend/` directory.

### Running PostgreSQL locally without Docker
```bash
# macOS via Homebrew
brew install postgresql@15
brew services start postgresql@15

# Create database
createdb neuroscan_ai
```

---

## Database Migrations (Alembic)

```bash
cd neuroscan-backend

# Apply all pending migrations (run before starting the server)
alembic upgrade head

# Create a new migration after changing SQLAlchemy models
alembic revision --autogenerate -m "describe your change"

# Downgrade one step
alembic downgrade -1
```

> **Important for deployment**: Always run `alembic upgrade head` as part of your release process, before the application starts serving traffic. The `Dockerfile` CMD handles this automatically.

---

## Running Tests & Coverage Report

```bash
cd neuroscan-backend

# Install test dependencies (included in requirements.txt)
# pytest, pytest-cov are already listed

# Run all test suites with a coverage report
pytest --cov=app tests/ --cov-report=term-missing

# Run individual suites
pytest tests/test_auth.py -v
pytest tests/test_routes.py -v
pytest tests/test_ai_pipeline.py -v
```

Expected output:
```
============================= test session starts =============================
collected N items
tests/test_auth.py     .......     [ auth + JWT ]
tests/test_routes.py   ..........  [ route integration ]
tests/test_ai_pipeline.py ...      [ AI pipeline + edge cases ]
=============================== N passed ==============================
```

---

## Retraining the AI Models

Trained model weights (`.h5`) are **not stored in this repository** due to file size. You must train them before the backend can run predictions.

### 1. Prepare the BraTS / Kaggle dataset
Download from: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Structure the data as:
```
data/
├── Training/
│   ├── notumor/
│   ├── glioma/
│   ├── meningioma/
│   └── pituitary/
└── Testing/
    ├── notumor/
    ...
```

### 2. Train the EfficientNetB0 classifier
```bash
cd neuroscan-backend
python app/ai/training/train_classifier.py
# Saves: app/ai/models/classifier_effnetb0.h5
```

### 3. Train the U-Net segmentation model
```bash
python app/ai/training/train_unet.py
# Saves: app/ai/models/unet_segmentation.h5
```

Training uses a **two-stage fine-tuning** strategy for the classifier (frozen base → unfreeze top 30 layers) and a **combined Dice + BCE loss** for the U-Net to handle tumour/background class imbalance.

---

## API Reference

Interactive Swagger UI is available when the backend is running:

- **Local**: http://localhost:8000/docs
- **Production**: https://your-backend.onrender.com/docs

### Key Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/api/v1/auth/register` | None | Create a new user account |
| `POST` | `/api/v1/auth/login` | None | Obtain a JWT access token |
| `GET` | `/api/v1/auth/me` | Any role | Get current user profile |
| `POST` | `/api/v1/predictions/upload` | patient, doctor | Upload MRI → classify + segment + heatmap |
| `GET` | `/api/v1/predictions/{id}` | owner/doctor/admin | Retrieve prediction detail + PDF path |
| `GET` | `/api/v1/predictions/patient/{id}` | owner/doctor/admin | List all predictions for a patient |
| `PATCH` | `/api/v1/predictions/{id}/review` | doctor | Submit radiologist verdict |
| `GET` | `/api/v1/doctor/queue` | doctor | Pending-review worklist |
| `GET` | `/api/v1/doctor/analytics` | doctor | Daily prediction trend data |
| `GET` | `/api/v1/admin/users` | admin | Search / list all users |
| `PATCH` | `/api/v1/admin/users/{id}` | admin | Update user role |
| `GET` | `/api/v1/admin/analytics` | admin | Global platform statistics |
| `POST` | `/api/v1/reports/{predId}/generate` | doctor, admin | Generate clinical PDF report |
| `GET` | `/api/v1/reports/{reportId}` | owner/doctor/admin | Retrieve report metadata + URL |

Static files (scans, heatmaps, PDFs) are served at: `GET /files/{path}`

---

## Frontend Deployment (Netlify / Vercel)

The frontend is a **zero-build static site** — no `npm install` required.

### Netlify
1. Connect your GitHub repository to Netlify.
2. Set **Base directory** to `neuroscan-frontend/`.
3. Leave **Build command** and **Publish directory** empty (or set publish to `neuroscan-frontend/`).
4. Update `neuroscan-frontend/js/config.js` with your production backend URL:
   ```js
   export const API_BASE_URL = "https://your-backend.onrender.com/api/v1";
   ```

### Vercel
1. Import the repository.
2. Set **Root Directory** to `neuroscan-frontend`.
3. Framework preset: **Other** (static).
4. No build commands needed.

---

## Backend Deployment (Render)

This repository includes a `render.yaml` for one-click Render deployment.

1. Push the repository to GitHub.
2. Go to [Render Dashboard](https://dashboard.render.com) → **New → Blueprint**.
3. Connect the repository — Render reads `render.yaml` automatically.
4. It provisions:
   - A **managed PostgreSQL 15** database.
   - A **Docker-based Web Service** for the FastAPI backend.
   - A persistent **disk** for uploaded files.
5. Set the `ALLOWED_ORIGINS` env var to your Netlify/Vercel frontend URL.

> **Note**: Free-tier Render instances have limited RAM (~512 MB). TensorFlow models require more memory. Upgrade to the **Starter** plan (512 MB → 2 GB) for reliable inference.

`alembic upgrade head` runs automatically as part of the Docker `CMD` before uvicorn starts.
