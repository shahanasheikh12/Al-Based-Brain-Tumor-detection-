import os
import sys
import pytest
import cv2
import numpy as np

# Add project root directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ai.classifier import predict, CLASS_NAMES
from app.ai.segmentation import predict_mask, overlay_mask
from app.ai.gradcam import generate_heatmap
from scratch.generate_dummy_dataset import generate_mock_mri

def test_inference_pipeline():
    """
    Validates that the image preprocessing, classifier, segmentation, and Grad-CAM
    explainability pipelines run end-to-end standalone on a mock MRI slice.
    """
    # 1. Generate a mock MRI slice containing a tumor
    mock_mri = generate_mock_mri(has_tumor=True)[0]  # Get BGR image array
    h, w = mock_mri.shape[:2]
    
    # 2. Encode mock array to PNG bytes
    success, encoded = cv2.imencode('.png', mock_mri)
    assert success, "OpenCV failed to encode mock MRI image to bytes."
    image_bytes = encoded.tobytes()
    
    # 3. Test Classifier Inference
    try:
        class_results = predict(image_bytes)
    except Exception as e:
        pytest.fail(f"Model classification failed with exception: {str(e)}")
        
    # Assert classification response shape and domains
    assert isinstance(class_results, dict), "Classification result must be a dictionary."
    assert "predicted_class" in class_results, "Response missing 'predicted_class'."
    assert "confidence_score" in class_results, "Response missing 'confidence_score'."
    assert "all_class_probabilities" in class_results, "Response missing 'all_class_probabilities'."
    
    assert class_results["predicted_class"] in CLASS_NAMES, f"Invalid predicted class '{class_results['predicted_class']}'."
    assert 0.0 <= class_results["confidence_score"] <= 1.0, f"Confidence score {class_results['confidence_score']} not in range [0, 1]."
    
    # 4. Test Segmentation predict_mask
    try:
        mask = predict_mask(mock_mri)
    except Exception as e:
        pytest.fail(f"U-Net predict_mask failed with exception: {str(e)}")
        
    assert isinstance(mask, np.ndarray), "Segmentation mask must be a numpy array."
    assert mask.shape == (h, w), f"Mask shape {mask.shape} does not match original dimensions {(h, w)}."
    assert set(np.unique(mask)).issubset({0, 255}), f"Mask pixels must be binary (0 or 255). Found values: {np.unique(mask)}"
    
    # 5. Test overlay_mask contour rendering
    try:
        overlaid_png = overlay_mask(mock_mri, mask)
    except Exception as e:
        pytest.fail(f"overlay_mask failed with exception: {str(e)}")
        
    assert isinstance(overlaid_png, bytes), "overlaid_mask output must be bytes."
    assert len(overlaid_png) > 0, "overlaid_mask returned empty bytes."
    
    # 6. Test Grad-CAM generate_heatmap
    try:
        predicted_class_name = class_results["predicted_class"]
        predicted_class_idx = CLASS_NAMES.index(predicted_class_name)
        heatmap_png = generate_heatmap(mock_mri, predicted_class_idx)
    except Exception as e:
        pytest.fail(f"generate_heatmap failed with exception: {str(e)}")
        
    assert isinstance(heatmap_png, bytes), "generate_heatmap output must be bytes."
    assert len(heatmap_png) > 0, "generate_heatmap returned empty bytes."


def test_corrupt_image_bytes_raises_value_error():
    """
    Verifies that feeding corrupt/non-image bytes to the classifier raises a ValueError,
    which the prediction route converts into a clean HTTP 400 Bad Request.
    """
    from app.ai.preprocess import read_image_to_array

    # 1. Completely random bytes (no image header)
    corrupt_bytes = b"\x00\x01\x02\x03\x04\x05garbage_data_that_is_not_an_image"
    with pytest.raises(ValueError, match="Could not decode image"):
        read_image_to_array(corrupt_bytes)

    # 2. Empty bytes
    with pytest.raises(ValueError, match="Could not decode image"):
        read_image_to_array(b"")

    # 3. Plain-text file masquerading as an image
    text_bytes = b"This is not an MRI scan. It is a plain text file."
    with pytest.raises(ValueError, match="Could not decode image"):
        read_image_to_array(text_bytes)


def test_notumor_scan_skips_segmentation():
    """
    Verifies that predict_mask and overlay_mask handle an atypical input
    (all-black image) without raising exceptions and return the correct types.
    Model pixel output is not asserted as it is architecture-dependent.
    """
    blank_image = np.zeros((224, 224, 3), dtype=np.uint8)

    # predict_mask must return an ndarray of the same spatial dimensions
    mask = predict_mask(blank_image)
    assert isinstance(mask, np.ndarray), "predict_mask should return ndarray."
    assert mask.shape == (224, 224), f"Mask shape mismatch: {mask.shape}"
    assert set(np.unique(mask)).issubset({0, 255}), "Mask must be binary (0 or 255)."

    # overlay_mask must return non-empty bytes regardless of mask content
    overlay_bytes = overlay_mask(blank_image, mask)
    assert isinstance(overlay_bytes, bytes), "overlay_mask must return bytes."
    assert len(overlay_bytes) > 0, "overlay_mask returned empty bytes."
