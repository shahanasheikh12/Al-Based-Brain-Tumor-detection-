import io
import cv2
import numpy as np
import pydicom

def read_image_to_array(image_bytes: bytes) -> np.ndarray:
    """
    Decodes raw image bytes (JPG, PNG, JPEG) into an OpenCV-ready BGR numpy array.
    Raises ValueError if decoding fails (empty, corrupt, or unsupported format).
    """
    if not image_bytes:
        raise ValueError("Could not decode image bytes. Unsupported or corrupted file format.")
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes. Unsupported or corrupted file format.")
    return image

def denoise_image(image: np.ndarray) -> np.ndarray:
    """
    Applies bilateral filtering to the image. 
    Bilateral filtering reduces noise (like high-frequency thermal scanner noise in MRIs)
    while preserving sharp edge details of anatomical structures.
    """
    # d = 9: Neighborhood diameter
    # sigmaColor = 75: Influence of colors that are close
    # sigmaSpace = 75: Influence of coordinates that are close
    return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)

def convert_dicom_to_png(dicom_bytes: bytes) -> bytes:
    """
    Parses a DICOM medical file, extracts the pixel array, normalizes its values
    to 8-bit grayscale range (0-255), and encodes it to PNG byte data.
    """
    try:
        # Load the DICOM dataset from bytes
        dicom_file = io.BytesIO(dicom_bytes)
        ds = pydicom.dcmread(dicom_file)
        
        # Extract pixel data
        if not hasattr(ds, 'pixel_array'):
            raise ValueError("DICOM file does not contain a valid pixel array.")
        
        pixel_array = ds.pixel_array.astype(float)
        
        # Apply Rescale Slope and Intercept if present (standard DICOM metadata)
        if 'RescaleSlope' in ds and 'RescaleIntercept' in ds:
            pixel_array = pixel_array * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
            
        # Normalize pixel values to 0.0 - 255.0
        min_val = np.min(pixel_array)
        max_val = np.max(pixel_array)
        
        if max_val > min_val:
            normalized = (pixel_array - min_val) / (max_val - min_val) * 255.0
        else:
            normalized = np.zeros_like(pixel_array)
            
        # Convert to 8-bit unsigned integer
        img_uint8 = normalized.astype(np.uint8)
        
        # Encode to PNG bytes
        success, encoded_img = cv2.imencode('.png', img_uint8)
        if not success:
            raise ValueError("OpenCV failed to encode pixel array to PNG.")
            
        return encoded_img.tobytes()
        
    except Exception as e:
        raise ValueError(f"Failed to process DICOM file: {str(e)}")
