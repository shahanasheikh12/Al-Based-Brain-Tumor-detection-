import os
import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model

def parse_args():
    parser = argparse.ArgumentParser(description="Train EfficientNetB0 Brain Tumor Classifier")
    parser.add_argument(
        "--dataset-path", 
        type=str, 
        required=True, 
        help="Path to the brain tumor dataset root folder (must contain train/test or train/val/test splits)"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=5, 
        help="Number of epochs to train the custom head in Stage 1"
    )
    parser.add_argument(
        "--fine-tune-epochs", 
        type=int, 
        default=10, 
        help="Number of epochs to fine-tune the top layers in Stage 2"
    )
    parser.add_argument(
        "--lr-head", 
        type=float, 
        default=1e-3, 
        help="Learning rate for training the head (Stage 1)"
    )
    parser.add_argument(
        "--lr-fine", 
        type=float, 
        default=1e-5, 
        help="Learning rate for fine-tuning the model (Stage 2)"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=32, 
        help="Training batch size"
    )
    return parser.parse_args()

def setup_datasets(dataset_path, batch_size):
    """
    Scans the dataset directory for training, testing, and validation folders.
    If validation is missing, splits the training directory into 80% train / 20% validation.
    """
    class_names = ['notumor', 'glioma', 'meningioma', 'pituitary']
    
    # Check common naming conventions for train/test/val splits
    train_dir = None
    for name in ["train", "Training"]:
        p = os.path.join(dataset_path, name)
        if os.path.exists(p):
            train_dir = p
            break
            
    test_dir = None
    for name in ["test", "Testing"]:
        p = os.path.join(dataset_path, name)
        if os.path.exists(p):
            test_dir = p
            break
            
    val_dir = None
    for name in ["val", "val_set", "validation", "Validation"]:
        p = os.path.join(dataset_path, name)
        if os.path.exists(p):
            val_dir = p
            break
            
    if not train_dir or not test_dir:
        raise FileNotFoundError(
            f"Could not find training or testing directories under {dataset_path}. "
            "Ensure folders are named 'train'/'Training' and 'test'/'Testing'."
        )

    print(f"Loading training data from: {train_dir}")
    print(f"Loading testing data from: {test_dir}")
    
    # If validation directory is present, use it. Otherwise, partition training set.
    if val_dir:
        print(f"Loading validation data from: {val_dir}")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            image_size=(224, 224),
            batch_size=batch_size,
            label_mode='categorical',
            class_names=class_names
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            image_size=(224, 224),
            batch_size=batch_size,
            label_mode='categorical',
            class_names=class_names
        )
    else:
        print("Validation directory not found. Creating a 20% split from training directory...")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=0.2,
            subset="training",
            seed=123,
            image_size=(224, 224),
            batch_size=batch_size,
            label_mode='categorical',
            class_names=class_names
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=0.2,
            subset="validation",
            seed=123,
            image_size=(224, 224),
            batch_size=batch_size,
            label_mode='categorical',
            class_names=class_names
        )
        
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode='categorical',
        class_names=class_names,
        shuffle=False  # Do not shuffle test set to verify predictions align with true labels
    )
    
    # Apply EfficientNetB0 standard preprocessing normalization to dataset tensors
    preprocess_func = tf.keras.applications.efficientnet.preprocess_input
    
    def preprocess_batch(images, labels):
        return preprocess_func(images), labels
        
    train_ds = train_ds.map(preprocess_batch, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(preprocess_batch, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.map(preprocess_batch, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Configure caching/prefetching for optimal performance
    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return train_ds, val_ds, test_ds, class_names

def build_efficientnet_model(num_classes=4):
    """
    Initializes pre-trained EfficientNetB0 backbone, freezes its base weights,
    and appends a custom classification head.
    """
    print("\nInitializing pre-trained EfficientNetB0 backbone...")
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze base model weights so we only train the classification head in Stage 1
    base_model.trainable = False
    
    # Create network head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)  # Dropout layer prevents overfitting on the final dense layer
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    return model, base_model

def main():
    args = parse_args()
    
    # 1. Setup datasets
    train_ds, val_ds, test_ds, class_names = setup_datasets(args.dataset_path, args.batch_size)
    
    # 2. Build model
    model, base_model = build_efficientnet_model(len(class_names))
    
    # =========================================================================
    # STAGE 1: Train the classification head
    # =========================================================================
    print(f"\n--- STAGE 1: Training classification head for {args.epochs} epochs ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr_head),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs
    )
    
    # =========================================================================
    # STAGE 2: Unfreeze and Fine-tune top layers
    # =========================================================================
    print(f"\n--- STAGE 2: Unfreezing top 30 layers and fine-tuning for {args.fine_tune_epochs} epochs ---")
    base_model.trainable = True
    
    # Re-freeze all layers EXCEPT the top 30 layers of the base model
    # This preserves basic low-level features (edges/curves) and adjusts high-level filters for MRI classification
    for layer in base_model.layers[:-30]:
        layer.trainable = False
        
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr_fine),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Dynamic callbacks: early stopping and learning rate scheduler
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=3, 
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.2, 
            patience=2, 
            min_lr=1e-7
        )
    ]
    
    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.fine_tune_epochs,
        callbacks=callbacks
    )
    
    # =========================================================================
    # EVALUATION
    # =========================================================================
    print("\n--- Evaluating trained model on Test Dataset ---")
    
    # Perform predictions
    y_pred_probs = model.predict(test_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Extract true labels
    y_true = []
    for _, labels in test_ds:
        y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_true = np.array(y_true)
    
    # Generate classification report
    print("\nClassification Metrics Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Render and save confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')
    plt.title("Confusion Matrix — EfficientNetB0 Brain Classifier")
    
    os.makedirs("app/ai/training", exist_ok=True)
    matrix_img_path = "app/ai/training/confusion_matrix.png"
    plt.savefig(matrix_img_path)
    plt.close()
    print(f"Saved confusion matrix plot to: {matrix_img_path}")
    
    # =========================================================================
    # EXPORT MODEL
    # =========================================================================
    model_save_dir = "app/ai/models"
    os.makedirs(model_save_dir, exist_ok=True)
    model_save_path = os.path.join(model_save_dir, "classifier_effnetb0.h5")
    
    model.save(model_save_path)
    print(f"\n[SUCCESS] Saved final classifier model to: {model_save_path}")

if __name__ == "__main__":
    main()
