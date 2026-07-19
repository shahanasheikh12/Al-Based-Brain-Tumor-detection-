import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Database Config
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./neuroscan.db")

# JWT/Auth Config
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "09d25e094faa6ca2556c818166b7a9563b93f7099f6f0f4caa6cf63b88e8d3e7")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

# File Upload Directory
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
