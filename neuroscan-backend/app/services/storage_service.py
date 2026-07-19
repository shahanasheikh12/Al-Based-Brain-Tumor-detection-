import os
from app.config import UPLOAD_DIR

def save_file(file_bytes: bytes, subfolder: str, filename: str) -> str:
    """
    Saves a binary file to the local storage directory and returns the virtual static URL path.
    This function signature isolates the file storage details, making it easy to swap 
    local filesystem writes with an S3-compatible cloud bucket later.
    
    Args:
        file_bytes: The raw binary data of the file to save.
        subfolder: Target sub-folder path relative to UPLOAD_DIR (e.g., 'predictions/42').
        filename: Name of the file to write.
        
    Returns:
        The relative virtual URL path that can be fetched via mounted static route (e.g., '/files/predictions/42/original.png').
    """
    # 1. Construct the physical directory path on the local filesystem
    target_dir = os.path.abspath(os.path.join(UPLOAD_DIR, subfolder))
    os.makedirs(target_dir, exist_ok=True)
    
    # 2. Write file bytes to disk
    physical_path = os.path.join(target_dir, filename)
    with open(physical_path, "wb") as f:
        f.write(file_bytes)
        
    # 3. Construct and return a web-compatible static URL path
    # Replace backslashes (Windows-specific paths) with standard forward slashes for URLs
    web_subfolder = subfolder.replace("\\", "/")
    return f"/files/{web_subfolder}/{filename}"
