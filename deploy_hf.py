"""
NeuroScan AI - Automated HF Spaces Deployment Script
Run with: HF_TOKEN=hf_xxx DATABASE_URL=postgresql://... python deploy_hf.py
"""
import sys
import os
from pathlib import Path

HF_TOKEN = os.environ.get("HF_TOKEN", "")
DATABASE_URL = os.environ.get("DATABASE_URL", "")
BACKEND_DIR = Path(__file__).parent / "neuroscan-backend"

SECRETS = {
    "DATABASE_URL": DATABASE_URL,
    "JWT_SECRET_KEY": "neuroscan_ai_production_jwt_secret_2024_xK9pL3mQ",
    "JWT_ALGORITHM": "HS256",
    "ACCESS_TOKEN_EXPIRE_MINUTES": "60",
    "UPLOAD_DIR": "uploads",
    "ALLOWED_ORIGINS": "*",
}

IGNORE_PATTERNS = [
    "*.db", "*.sqlite", "*.sqlite3",
    "__pycache__", "*.pyc",
    ".env", ".env.*",
    "uploads/*",
    ".coverage", "htmlcov",
    "test_*.db",
    ".pytest_cache",
    "*.log",
]

def main():
    from huggingface_hub import HfApi

    api = HfApi(token=HF_TOKEN)

    print("[1/4] Getting HF username...")
    user = api.whoami()
    username = user["name"]
    print("      Logged in as: " + username)

    space_id = username + "/neuroscan-backend"
    print("\n[2/4] Creating HF Space: " + space_id)
    try:
        api.create_repo(
            repo_id=space_id,
            repo_type="space",
            space_sdk="docker",
            private=False,
            exist_ok=True,
        )
        print("      [OK] Space ready: https://huggingface.co/spaces/" + space_id)
    except Exception as e:
        print("      [WARN] " + str(e))

    print("\n[3/4] Setting environment secrets...")
    for key, value in SECRETS.items():
        try:
            api.add_space_secret(repo_id=space_id, key=key, value=value)
            print("      [OK] " + key)
        except Exception as e:
            print("      [WARN] " + key + ": " + str(e))

    print("\n[4/4] Uploading backend files (including model weights, ~35MB)...")
    print("      Please wait...")
    try:
        api.upload_folder(
            folder_path=str(BACKEND_DIR),
            repo_id=space_id,
            repo_type="space",
            ignore_patterns=IGNORE_PATTERNS,
            commit_message="feat: deploy NeuroScan AI backend",
        )
        print("      [OK] All files uploaded!")
    except Exception as e:
        print("      [FAIL] Upload error: " + str(e))
        sys.exit(1)

    hf_url = "https://" + username.replace("_", "-") + "-neuroscan-backend.hf.space"
    print("\n" + "="*55)
    print("  DEPLOYMENT COMPLETE!")
    print("="*55)
    print("  Space   : https://huggingface.co/spaces/" + space_id)
    print("  API URL : " + hf_url)
    print("  Swagger : " + hf_url + "/docs")
    print("="*55)
    print("\n  HF is building the Docker image now (~5-10 min).")
    print("  Watch progress at:")
    print("  https://huggingface.co/spaces/" + space_id)
    print("")
    print("BACKEND_URL=" + hf_url)
    return hf_url

if __name__ == "__main__":
    main()
