import os
import cv2
import numpy as np

def generate_mock_mri(has_tumor=False):
    """
    Generates a mock 224x224 RGB MRI slice along with a binary segmentation mask.
    Uses OpenCV to draw an oval skull, inner brain matter, and a bright tumor lesion.
    Returns: (mri_image, mask_image)
    """
    # 1. Create a blank dark image and mask
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    mask = np.zeros((224, 224, 1), dtype=np.uint8)
    
    # 2. Draw a brain-like oval outline (skull) and fill it with low gray intensity
    cv2.ellipse(img, (112, 112), (80, 70), 0, 0, 360, (40, 40, 42), -1)
    cv2.ellipse(img, (112, 112), (78, 68), 0, 0, 360, (20, 20, 22), -1)
    
    # 3. Draw internal brain matter (ventricles and fissures)
    cv2.ellipse(img, (112, 112), (40, 35), 0, 0, 360, (30, 30, 32), -1)
    cv2.line(img, (112, 44), (112, 180), (12, 12, 14), 2)
    
    # 4. Draw a tumor lesion if requested (a bright spot with fuzzy edges)
    if has_tumor:
        # Draw a bright outer region in image
        cv2.circle(img, (130, 100), 16, (130, 130, 132), -1)
        # Draw a brighter inner core in image
        cv2.circle(img, (128, 98), 8, (210, 210, 212), -1)
        # Draw solid white circle in binary mask matching tumor location
        cv2.circle(mask, (130, 100), 16, 255, -1)
        
    # Apply a light Gaussian blur to simulate scanner noise/smoothness
    img_blurred = cv2.GaussianBlur(img, (5, 5), 0)
    
    return img_blurred, mask

def create_classification_dataset(base_path="data/dummy_dataset"):
    splits = ["train", "test"]
    classes = ["notumor", "glioma", "meningioma", "pituitary"]
    
    for split in splits:
        for cls in classes:
            folder_path = os.path.join(base_path, split, cls)
            os.makedirs(folder_path, exist_ok=True)
            
            # Generate 10 images per class for training and 5 for testing
            num_images = 10 if split == "train" else 5
            for i in range(num_images):
                has_tumor = (cls != "notumor")
                mri, _ = generate_mock_mri(has_tumor=has_tumor)
                
                filename = f"{cls}_mock_{i}.png"
                filepath = os.path.join(folder_path, filename)
                cv2.imwrite(filepath, mri)
                
    print(f"Successfully generated classification dummy dataset at: {base_path}")

def create_segmentation_dataset(base_path="data/dummy_unet"):
    """
    Creates a paired U-Net segmentation folder structure with parallel 'images' and 'masks' directories.
    """
    images_dir = os.path.join(base_path, "images")
    masks_dir = os.path.join(base_path, "masks")
    
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)
    
    # Generate 15 paired samples (12 with tumors, 3 without)
    for i in range(15):
        has_tumor = (i >= 3)
        mri, mask = generate_mock_mri(has_tumor=has_tumor)
        
        cv2.imwrite(os.path.join(images_dir, f"scan_{i}.png"), mri)
        cv2.imwrite(os.path.join(masks_dir, f"scan_{i}.png"), mask)
        
    print(f"Successfully generated segmentation dummy dataset at: {base_path}")

if __name__ == "__main__":
    create_classification_dataset()
    create_segmentation_dataset()
