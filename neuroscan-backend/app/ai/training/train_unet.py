import os
import glob
import argparse
import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras import layers, Model

def parse_args():
    parser = argparse.ArgumentParser(description="Train U-Net Tumor Segmentation Model")
    parser.add_argument(
        "--dataset-path", 
        type=str, 
        required=True, 
        help="Path to the dummy segmentation dataset (must contain images/ and masks/)"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=10, 
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=8, 
        help="Training batch size"
    )
    parser.add_argument(
        "--lr", 
        type=float, 
        default=1e-4, 
        help="Learning rate for Adam optimizer"
    )
    return parser.parse_args()

# =========================================================================
# LOSS FUNCTIONS & METRICS
# =========================================================================
def dice_coefficient(y_true, y_pred, smooth=1e-5):
    """
    Computes the Dice similarity coefficient (F1-score for pixel classification).
    Measures overlap between true and predicted binary masks.
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    """Loss function formulated from Dice coefficient (minimizing 1 - Dice)."""
    return 1.0 - dice_coefficient(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    """
    Combined Loss: Binary Cross-Entropy (BCE) + Dice Loss.
    BCE measures per-pixel loss, while Dice Loss optimizes for spatial overlaps.
    Crucial for handling class imbalances (small tumor size vs large background).
    """
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce = K.mean(bce)
    dl = dice_loss(y_true, y_pred)
    return bce + dl

def iou_metric(y_true, y_pred, smooth=1e-5):
    """Intersection over Union (IoU) / Jaccard Index metric."""
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    total = K.sum(y_true_f) + K.sum(y_pred_f)
    union = total - intersection
    return (intersection + smooth) / (union + smooth)

# =========================================================================
# DATASET SETUP
# =========================================================================
def setup_unet_datasets(dataset_path, batch_size, image_size=(128, 128)):
    """
    Pairs raw MRI scans and binary tumor mask paths.
    Splits files into 80% train / 20% validation.
    """
    img_paths = sorted(glob.glob(os.path.join(dataset_path, "images", "*.png")))
    mask_paths = sorted(glob.glob(os.path.join(dataset_path, "masks", "*.png")))
    
    if not img_paths:
        raise FileNotFoundError(f"No mock PNG images found under '{dataset_path}/images/'.")
    if len(img_paths) != len(mask_paths):
        raise ValueError(f"Mismatch between images ({len(img_paths)}) and masks ({len(mask_paths)}).")
        
    num_samples = len(img_paths)
    indices = np.arange(num_samples)
    np.random.seed(42)
    np.random.shuffle(indices)
    
    # 20% validation split
    val_split = int(num_samples * 0.2)
    val_indices = indices[:val_split]
    train_indices = indices[val_split:]
    
    train_img = [img_paths[i] for i in train_indices]
    train_mask = [mask_paths[i] for i in train_indices]
    val_img = [img_paths[i] for i in val_indices]
    val_mask = [mask_paths[i] for i in val_indices]
    
    def load_pair(img_path, mask_path):
        # Read and resize image (grayscale channel = 1)
        img = tf.io.decode_png(tf.io.read_file(img_path), channels=1)
        img = tf.image.resize(img, image_size)
        img = tf.cast(img, tf.float32) / 255.0  # normalize pixels to [0.0, 1.0]
        
        # Read and resize mask
        mask = tf.io.decode_png(tf.io.read_file(mask_path), channels=1)
        mask = tf.image.resize(mask, image_size)
        mask = tf.cast(mask > 127, tf.float32)  # threshold to make strictly binary [0.0, 1.0]
        return img, mask
        
    # Build Train Dataset pipeline
    train_ds = tf.data.Dataset.from_tensor_slices((train_img, train_mask))
    train_ds = train_ds.map(load_pair, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    # Build Val Dataset pipeline
    val_ds = None
    if val_split > 0:
        val_ds = tf.data.Dataset.from_tensor_slices((val_img, val_mask))
        val_ds = val_ds.map(load_pair, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
    return train_ds, val_ds

# =========================================================================
# MODEL ARCHITECTURE
# =========================================================================
def build_unet(input_shape=(128, 128, 1)):
    """
    Standard U-Net encoder-decoder network with skip connections.
    """
    inputs = layers.Input(input_shape)
    
    # --- CONTRACTING PATH (ENCODER) ---
    # Block 1
    c1 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.BatchNormalization()(c1)
    c1 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(c1)
    c1 = layers.BatchNormalization()(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    
    # Block 2
    c2 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.BatchNormalization()(c2)
    c2 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c2)
    c2 = layers.BatchNormalization()(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    
    # Block 3
    c3 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.BatchNormalization()(c3)
    c3 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c3)
    c3 = layers.BatchNormalization()(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)
    
    # --- BRIDGE / BOTTLENECK ---
    c4 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p3)
    c4 = layers.BatchNormalization()(c4)
    c4 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c4)
    c4 = layers.BatchNormalization()(c4)
    
    # --- EXPANDING PATH (DECODER) ---
    # Block 5
    u5 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c4)
    u5 = layers.concatenate([u5, c3])  # skip connection from Block 3
    c5 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u5)
    c5 = layers.BatchNormalization()(c5)
    c5 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c5)
    c5 = layers.BatchNormalization()(c5)
    
    # Block 6
    u6 = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = layers.concatenate([u6, c2])  # skip connection from Block 2
    c6 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(u6)
    c6 = layers.BatchNormalization()(c6)
    c6 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c6)
    c6 = layers.BatchNormalization()(c6)
    
    # Block 7
    u7 = layers.Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = layers.concatenate([u7, c1])  # skip connection from Block 1
    c7 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(u7)
    c7 = layers.BatchNormalization()(c7)
    c7 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(c7)
    c7 = layers.BatchNormalization()(c7)
    
    # Classification layer (binary classification per pixel using Sigmoid)
    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(c7)
    
    model = Model(inputs=[inputs], outputs=[outputs])
    return model

def main():
    args = parse_args()
    
    # 1. Prepare datasets
    train_ds, val_ds = setup_unet_datasets(args.dataset_path, args.batch_size)
    
    # 2. Build model
    model = build_unet(input_shape=(128, 128, 1))
    model.summary()
    
    # 3. Compile model with custom loss and metrics
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=bce_dice_loss,
        metrics=[dice_coefficient, iou_metric]
    )
    
    # 4. Train
    print(f"\n--- Training U-Net for {args.epochs} epochs ---")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs
    )
    
    # 5. Export model
    model_save_dir = "app/ai/models"
    os.makedirs(model_save_dir, exist_ok=True)
    model_save_path = os.path.join(model_save_dir, "unet_segmentation.h5")
    
    # Register custom objects when exporting (enables easy model reloading later)
    model.save(model_save_path)
    print(f"\n[SUCCESS] Saved U-Net segmentation model to: {model_save_path}")

if __name__ == "__main__":
    main()
