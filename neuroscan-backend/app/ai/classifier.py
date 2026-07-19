import os
import cv2
import numpy as np
import tensorflow as tf
from app.ai.preprocess import read_image_to_array

# Define absolute model path
MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "models", "classifier_effnetb0.h5")
)

# Load classifier model once at import time
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"AI Classifier model loaded successfully from: {MODEL_PATH}")
    except Exception as e:
        print(f"Warning: Failed to load AI Classifier model at import time: {e}")
else:
    print(f"Warning: AI Classifier model file not found at: {MODEL_PATH}. Training is required before predictions.")

CLASS_NAMES = ['notumor', 'glioma', 'meningioma', 'pituitary']

def preprocess(image_bytes: bytes) -> np.ndarray:
    """
    Decodes raw image bytes, resizes to 224x224 (required by EfficientNetB0),
    converts BGR to RGB, adds a batch dimension, and applies EfficientNet's preprocess_input.
    Returns: Batch-ready numpy array of shape (1, 224, 224, 3)
    """
    # 1. Decode raw bytes to OpenCV image (BGR format)
    img_bgr = read_image_to_array(image_bytes)
    
    # 2. Resize to 224x224
    img_resized = cv2.resize(img_bgr, (224, 224))
    
    # 3. Convert BGR to RGB (model was trained on RGB channels)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    # 4. Expand dimensions to (1, 224, 224, 3)
    img_batch = np.expand_dims(img_rgb, axis=0).astype(np.float32)
    
    # 5. Normalize using standard EfficientNet preprocess_input
    preprocessed = tf.keras.applications.efficientnet.preprocess_input(img_batch)
    
    # Return as numpy array if it is a TF tensor
    if isinstance(preprocessed, tf.Tensor):
        return preprocessed.numpy()
        
    return preprocessed

def predict(image_bytes: bytes) -> dict:
    """
    Runs model classification on the provided image bytes.
    Returns: {
        'predicted_class': str,
        'confidence_score': float,
        'all_class_probabilities': dict
    }
    """
    global model
    if model is None:
        # Attempt to load model dynamically if it wasn't available at import time
        if os.path.exists(MODEL_PATH):
            try:
                model = tf.keras.models.load_model(MODEL_PATH)
            except Exception as e:
                raise RuntimeError(f"Classifier model is not loaded and failed loading: {e}")
        else:
            raise FileNotFoundError(
                f"Classifier model file not found at {MODEL_PATH}. "
                "You must train the model using 'train_classifier.py' first."
            )
            
    # 1. Preprocess the input image
    preprocessed_img = preprocess(image_bytes)
    
    # 2. Run model prediction
    predictions = model.predict(preprocessed_img)
    probabilities = predictions[0]  # Extract first entry from batch
    
    # 3. Compile output dictionary
    pred_idx = np.argmax(probabilities)
    predicted_class = CLASS_NAMES[pred_idx]
    confidence_score = float(probabilities[pred_idx])
    
    all_class_probabilities = {
        CLASS_NAMES[i]: float(probabilities[i]) for i in range(len(CLASS_NAMES))
    }
    
    return {
        "predicted_class": predicted_class,
        "confidence_score": confidence_score,
        "all_class_probabilities": all_class_probabilities
    }
