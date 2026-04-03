"""
Optimized Training Script for Deepfake Detection Model

Improvements:
1. Resizes images to 128x128 before HOG extraction (faster processing)
2. Uses batch processing (1000 images per batch)
3. Better memory management
4. Shows more detailed progress information
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from skimage.feature import hog
from tqdm import tqdm
import joblib

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def load_image_paths(data_dir):
    """Load image paths from train/test directories."""
    train_paths = []
    train_labels = []
    test_paths = []
    test_labels = []
    
    # Load training data
    print("📁 Loading training image paths...")
    for label, cls in enumerate(['real', 'fake']):
        cls_path = os.path.join(data_dir, 'train', cls)
        if os.path.exists(cls_path):
            for img_name in os.listdir(cls_path):
                img_path = os.path.join(cls_path, img_name)
                if os.path.isfile(img_path) and img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    train_paths.append(img_path)
                    train_labels.append(label)
    
    print(f"✓ Training images: {len(train_paths)} ({sum(1 for l in train_labels if l == 0)} real, {sum(1 for l in train_labels if l == 1)} fake)")
    
    # Load test data
    print("📁 Loading test image paths...")
    for label, cls in enumerate(['real', 'fake']):
        cls_path = os.path.join(data_dir, 'test', cls)
        if os.path.exists(cls_path):
            for img_name in os.listdir(cls_path):
                img_path = os.path.join(cls_path, img_name)
                if os.path.isfile(img_path) and img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    test_paths.append(img_path)
                    test_labels.append(label)
    
    print(f"✓ Test images: {len(test_paths)} ({sum(1 for l in test_labels if l == 0)} real, {sum(1 for l in test_labels if l == 1)} fake)")
    
    return np.array(train_paths), np.array(train_labels), np.array(test_paths), np.array(test_labels)


def extract_hog_features(image_path, image_size=(128, 128)):
    """Extract HOG features from a single image."""
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        # Convert to grayscale
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Resize for efficiency (128x128 instead of full resolution)
        img_resized = cv2.resize(img_gray, image_size)
        
        # Extract HOG features with optimized parameters
        features = hog(
            img_resized,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys',
            channel_axis=None
        )
        
        return features
    except Exception as e:
        print(f"❌ Error processing {image_path}: {e}")
        return None


def extract_features_batch(image_paths, batch_size=1000):
    """Extract features from all images using batch processing."""
    print(f"\n🔍 Extracting features from {len(image_paths)} images (batch size: {batch_size})...")
    
    all_features = []
    valid_paths = []
    
    # Process in batches
    num_batches = (len(image_paths) + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(num_batches), desc="Processing batches"):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(image_paths))
        batch_paths = image_paths[batch_start:batch_end]
        
        # Extract features for this batch
        batch_features = []
        for img_path in batch_paths:
            features = extract_hog_features(img_path)
            if features is not None:
                batch_features.append(features)
                valid_paths.append(img_path)
        
        if batch_features:
            all_features.extend(batch_features)
    
    if len(all_features) == 0:
        raise RuntimeError("No features could be extracted from images")
    
    print(f"✓ Successfully extracted {len(all_features)} features")
    return np.array(all_features), valid_paths


def main():
    """Main training pipeline."""
    
    DATA_DIR = 'dataset'
    MODEL_SAVE_PATH = 'deepfake_model_optimized.pkl'
    
    try:
        # Step 1: Load image paths
        print("\n" + "="*60)
        print("📂 LOADING DATASETS")
        print("="*60)
        
        train_paths, train_labels, test_paths, test_labels = load_image_paths(DATA_DIR)
        
        # Step 2: Extract features
        print("\n" + "="*60)
        print("🔨 EXTRACTING FEATURES")
        print("="*60)
        
        train_features, valid_train_paths = extract_features_batch(train_paths, batch_size=1000)
        
        # Update labels for valid images
        valid_indices = [i for i, path in enumerate(train_paths) if path in valid_train_paths]
        train_labels_valid = train_labels[valid_indices]
        
        # Extract test features
        print("\n📊 Extracting test features...")
        test_features, valid_test_paths = extract_features_batch(test_paths, batch_size=1000)
        
        # Update test labels for valid images
        valid_test_indices = [i for i, path in enumerate(test_paths) if path in valid_test_paths]
        test_labels_valid = test_labels[valid_test_indices]
        
        # Step 3: Train model
        print("\n" + "="*60)
        print("🔨 TRAINING MODEL")
        print("="*60 + "\n")
        
        print("🔨 Creating Random Forest classifier (n_jobs=-1 for parallel processing)...")
        model = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42, verbose=1)
        
        print("📚 Training on {} samples...".format(len(train_features)))
        model.fit(train_features, train_labels_valid)
        print("✓ Model training completed!")
        
        # Step 4: Evaluate
        print("\n" + "="*60)
        print("📊 EVALUATING MODEL")
        print("="*60 + "\n")
        
        print("🔍 Making predictions on test set...")
        y_pred = model.predict(test_features)
        
        # Metrics
        accuracy = accuracy_score(test_labels_valid, y_pred)
        precision = precision_score(test_labels_valid, y_pred, zero_division=0)
        recall = recall_score(test_labels_valid, y_pred, zero_division=0)
        f1 = f1_score(test_labels_valid, y_pred, zero_division=0)
        cm = confusion_matrix(test_labels_valid, y_pred)
        
        print(f"\n✓ Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"✓ Precision: {precision:.4f} ({precision*100:.2f}%)")
        print(f"✓ Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"✓ F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
        print(f"\n📈 Confusion Matrix:")
        print(f"   Predicted:  Real  Fake")
        print(f"   Real:       {cm[0][0]:5d} {cm[0][1]:5d}")
        print(f"   Fake:       {cm[1][0]:5d} {cm[1][1]:5d}")
        
        # Step 5: Save model
        print("\n" + "="*60)
        print("💾 SAVING MODEL")
        print("="*60 + "\n")
        
        print(f"💾 Saving model to {MODEL_SAVE_PATH}...")
        joblib.dump(model, MODEL_SAVE_PATH)
        
        file_size = os.path.getsize(MODEL_SAVE_PATH) / (1024 * 1024)
        print(f"✓ Model saved successfully! ({file_size:.2f} MB)")
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
