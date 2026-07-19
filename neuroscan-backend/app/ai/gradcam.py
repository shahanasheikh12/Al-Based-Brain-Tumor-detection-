import os
import cv2
import numpy as np
import tensorflow as tf
from app.ai.classifier import model as classifier_model, MODEL_PATH

# Grad-CAM sub-model wrapper
grad_model = None

def get_grad_model():
    """
    Initializes the Grad-CAM sub-model which exposes both the last convolutional 
    layer activations and the final prediction outputs of the classifier.
    """
    global grad_model, classifier_model
    if grad_model is not None:
        return grad_model
        
    # Load model if not already cached
    if classifier_model is None:
        if os.path.exists(MODEL_PATH):
            try:
                classifier_model = tf.keras.models.load_model(MODEL_PATH)
            except Exception as e:
                raise RuntimeError(f"Could not load classification model for Grad-CAM: {e}")
        else:
            raise FileNotFoundError(f"Classifier model file not found at {MODEL_PATH} for Grad-CAM.")
            
    # Locate the last convolutional layer dynamically (usually 'top_activation' in EfficientNet)
    last_conv_layer_name = None
    for layer in reversed(classifier_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D) or layer.name == 'top_activation':
            last_conv_layer_name = layer.name
            break
            
    if last_conv_layer_name is None:
        raise ValueError("Failed to locate any Conv2D layers in the classifier backbone.")
        
    # Build sub-model that returns the conv layer activations and output logits
    grad_model = tf.keras.models.Model(
        inputs=[classifier_model.input],
        outputs=[classifier_model.get_layer(last_conv_layer_name).output, classifier_model.output]
    )
    return grad_model

def generate_heatmap(original_image: np.ndarray, predicted_class_index: int) -> bytes:
    """
    Computes Grad-CAM gradients for the predicted class index, maps them to a JET colormap,
    overlays it on the original image at 40% opacity, and encodes the result to PNG bytes.
    """
    # 1. Retrieve sub-model
    g_model = get_grad_model()
    
    h, w = original_image.shape[:2]
    
    # 2. Resize and normalize BGR image for model feed
    img_resized = cv2.resize(original_image, (224, 224))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_batch = np.expand_dims(img_rgb, axis=0).astype(np.float32)
    preprocessed_img = tf.keras.applications.efficientnet.preprocess_input(img_batch)
    
    # 3. Compute gradients using tf.GradientTape
    with tf.GradientTape() as tape:
        conv_outputs, predictions = g_model(preprocessed_img)
        # Score for target class
        score = predictions[:, predicted_class_index]
        
    # Compute gradients of class score with respect to convolutional layer outputs
    grads = tape.gradient(score, conv_outputs)
    
    # 4. Average gradients across height and width dimensions to get channel weights (alpha)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # 5. Weighted combination of channel activations
    conv_outputs = conv_outputs[0]  # Remove batch dimension
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # 6. Apply ReLU activation (only keep positive influences) and normalize
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0.0:
        heatmap = heatmap / max_val
        
    heatmap_np = heatmap.numpy()
    
    # 7. Resize heatmap to original image dimensions
    heatmap_resized = cv2.resize(heatmap_np, (w, h))
    
    # 8. Scale to [0, 255] and apply the JET colormap (Red = high influence, Blue = low)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # 9. Superimpose on BGR original image
    original_color = original_image.copy()
    if len(original_color.shape) == 2 or original_color.shape[2] == 1:
        original_color = cv2.cvtColor(original_color, cv2.COLOR_GRAY2BGR)
        
    # Combine original image (60% weight) and colored heatmap (40% weight)
    overlaid_image = cv2.addWeighted(original_color, 0.6, colored_heatmap, 0.4, 0)
    
    # 10. Encode image to PNG byte stream
    success, encoded = cv2.imencode('.png', overlaid_image)
    if not success:
        raise ValueError("OpenCV failed to encode Grad-CAM overlay image to PNG bytes.")
        
    return encoded.tobytes()
