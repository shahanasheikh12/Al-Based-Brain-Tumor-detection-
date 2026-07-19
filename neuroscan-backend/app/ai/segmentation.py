import os
import cv2
import numpy as np
import tensorflow as tf

# Define absolute U-Net model path
MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "models", "unet_segmentation.h5")
)

# Load U-Net model once at import time
model = None
if os.path.exists(MODEL_PATH):
    try:
        # Load with compile=False as we only use the model for forward-pass inference,
        # which bypasses the need to define custom training losses/metrics in memory.
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print(f"U-Net Segmentation model loaded successfully from: {MODEL_PATH}")
    except Exception as e:
        print(f"Warning: Failed to load U-Net model at import time: {e}")
else:
    print(f"Warning: U-Net model file not found at: {MODEL_PATH}. Training is required.")

def predict_mask(image_array: np.ndarray) -> np.ndarray:
    """
    Accepts BGR original image array, converts it to grayscale, runs it through U-Net,
    and returns a binary mask resized back to the original image dimensions.
    Returns: Grayscale uint8 numpy array (255 represents tumor, 0 represents background).
    """
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            try:
                model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            except Exception as e:
                raise RuntimeError(f"U-Net model is not loaded and failed loading: {e}")
        else:
            raise FileNotFoundError(
                f"U-Net segmentation model file not found at {MODEL_PATH}. "
                "You must train the model using 'train_unet.py' first."
            )
            
    h, w = image_array.shape[:2]
    
    # 1. Convert BGR to Grayscale (U-Net input expects 1 channel)
    if len(image_array.shape) == 3 and image_array.shape[2] == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_array.copy()
        
    # 2. Resize to 128x128 (model's training input shape)
    gray_resized = cv2.resize(gray, (128, 128))
    
    # 3. Normalize pixel values to range [0.0, 1.0]
    normalized = gray_resized.astype(np.float32) / 255.0
    
    # 4. Expand dimensions to (1, 128, 128, 1) batch shape
    input_tensor = np.expand_dims(np.expand_dims(normalized, axis=0), axis=-1)
    
    # 5. Predict mask (forward pass)
    predictions = model.predict(input_tensor)
    pred_mask = predictions[0, :, :, 0]  # Squeeze out batch and channel dimensions
    
    # 6. Apply sigmoid threshold (0.5) and scale to uint8 range [0, 255]
    binary_mask = (pred_mask > 0.5).astype(np.uint8) * 255
    
    # 7. Resize mask back to original size (INTER_NEAREST is crucial for binary labels)
    mask_resized = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    
    return mask_resized

def overlay_mask(original_image: np.ndarray, mask: np.ndarray) -> bytes:
    """
    Highlights the tumor boundary on the original BGR image with a solid red contour
    and fills the interior with a 25% semi-transparent red wash.
    Returns: Encoded PNG byte data.
    """
    overlay = original_image.copy()
    
    # Convert grayscale original image to BGR color space to allow drawing colored overlays
    if len(overlay.shape) == 2 or overlay.shape[2] == 1:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
        
    # Find boundary contours in the binary mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw contour outlines in Red (BGR: 0, 0, 255) with thickness 2
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
    
    # Add a transparent red wash over the tumor interior
    wash = np.zeros_like(overlay)
    cv2.drawContours(wash, contours, -1, (0, 0, 255), -1)  # -1 thickness fills the contour
    cv2.addWeighted(overlay, 1.0, wash, 0.25, 0, overlay)
    
    # Encode back to PNG bytes
    success, encoded = cv2.imencode('.png', overlay)
    if not success:
        raise ValueError("Could not encode overlaid image array to PNG bytes.")
        
    return encoded.tobytes()
