"""
Training Script for Deepfake Detection Model using scikit-learn

This script:
1. Loads training and test datasets from directory structure
2. Extracts HOG features from images
3. Trains a Random Forest classifier
4. Evaluates performance on test data
5. Saves the trained model
"""

import os
import sys
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm

# Add src to path so we can import the model module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.model import create_deepfake_model


def load_image_paths(data_dir):
    """
    Loads image paths and labels from directory structure.
    
    Expected directory structure:
    dataset/
    ├── train/
    │   ├── real/
    │   │   ├── image1.jpg
    │   │   ├── image2.jpg
    │   │   └── ...
    │   └── fake/
    │       ├── image1.jpg
    │       ├── image2.jpg
    │       └── ...
    └── test/
        ├── real/
        │   └── ...
        └── fake/
            └── ...
    
    Args:
        data_dir (str): Root directory containing 'train' and 'test' folders
    
    Returns:
        tuple: (train_paths, train_labels, test_paths, test_labels)
    """
    
    # Check if dataset directories exist
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")
    
    train_paths = []
    train_labels = []
    test_paths = []
    test_labels = []
    
    # Load training data
    print("📁 Loading training image paths...")
    for label, cls in enumerate(['real', 'fake']):
        cls_path = os.path.join(train_dir, cls)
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
        cls_path = os.path.join(test_dir, cls)
        if os.path.exists(cls_path):
            for img_name in os.listdir(cls_path):
                img_path = os.path.join(cls_path, img_name)
                if os.path.isfile(img_path) and img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    test_paths.append(img_path)
                    test_labels.append(label)
    
    print(f"✓ Test images: {len(test_paths)} ({sum(1 for l in test_labels if l == 0)} real, {sum(1 for l in test_labels if l == 1)} fake)")
    
    return np.array(train_paths), np.array(train_labels), np.array(test_paths), np.array(test_labels)


def extract_features_batch(model, image_paths):
    """
    Extract features from a batch of images.
    
    Args:
        model: DeepfakeDetectionModel instance
        image_paths (np.ndarray): Array of image paths
    
    Returns:
        np.ndarray: Feature matrix (n_samples, n_features)
    """
    
    features_list = []
    
    print(f"🔍 Extracting features from {len(image_paths)} images...")
    for img_path in tqdm(image_paths, desc="Extracting features"):
        try:
            features = model.extract_features(img_path)
            features_list.append(features)
        except Exception as e:
            print(f"Warning: Could not process {img_path}: {e}")
            continue
    
    if len(features_list) == 0:
        raise RuntimeError("No features could be extracted from images")
    
    return np.array(features_list)


def main():
    """
    Main training pipeline.
    
    Steps:
    1. Load image paths from dataset
    2. Extract HOG features
    3. Create and train Random Forest model
    4. Evaluate on test data
    5. Save trained model
    """
    
    # Configuration
    DATA_DIR = r'C:\Users\Shubh\Documents\deepfake-detector\dataset'
    MODEL_SAVE_PATH = 'deepfake_model.pkl'
    
    try:
        # Step 1: Load image paths
        print("\n" + "="*60)
        print("📂 LOADING DATASETS")
        print("="*60 + "\n")
        
        train_paths, train_labels, test_paths, test_labels = load_image_paths(DATA_DIR)
        
        # Step 2: Create model
        print("\n" + "="*60)
        print("🔨 CREATING MODEL")
        print("="*60 + "\n")
        
        print("🔨 Creating Random Forest model with HOG features...")
        model = create_deepfake_model(n_estimators=100)
        print("✓ Model created successfully!")
        
        # Step 3: Extract features
        print("\n" + "="*60)
        print("🔍 EXTRACTING FEATURES")
        print("="*60 + "\n")
        
        X_train = extract_features_batch(model, train_paths)
        X_test = extract_features_batch(model, test_paths)
        
        print(f"\n✓ Feature extraction completed!")
        print(f"  - Training features shape: {X_train.shape}")
        print(f"  - Test features shape: {X_test.shape}")
        
        # Step 4: Train model
        print("\n" + "="*60)
        print("🚀 TRAINING MODEL")
        print("="*60 + "\n")
        
        model.train(X_train, train_labels)
        
        # Step 5: Evaluate on test data
        print("\n" + "="*60)
        print("📊 EVALUATING MODEL")
        print("="*60 + "\n")
        
        # Make predictions
        y_pred = model.model.predict(X_test)
        y_pred_proba = model.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, y_pred)
        precision = precision_score(test_labels, y_pred)
        recall = recall_score(test_labels, y_pred)
        f1 = f1_score(test_labels, y_pred)
        
        # Print metrics
        print(f"Test Accuracy:  {accuracy*100:.2f}%")
        print(f"Test Precision: {precision*100:.2f}%")
        print(f"Test Recall:    {recall*100:.2f}%")
        print(f"Test F1 Score:  {f1:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"  True Negatives (Real correctly classified):  {cm[0, 0]}")
        print(f"  False Positives (Real classified as Fake):   {cm[0, 1]}")
        print(f"  False Negatives (Fake classified as Real):   {cm[1, 0]}")
        print(f"  True Positives (Fake correctly classified):  {cm[1, 1]}")
        
        # Step 6: Save model
        print("\n" + "="*60)
        print("💾 SAVING MODEL")
        print("="*60 + "\n")
        
        model.save(MODEL_SAVE_PATH)
        
        print(f"\n{'='*60}")
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print(f"{'='*60}")
        print(f"Model saved as: {MODEL_SAVE_PATH}")
        print(f"Final Test Accuracy: {accuracy*100:.2f}%")
        print(f"{'='*60}\n")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print(f"\nPlease ensure your dataset is organized as:")
        print(f"  dataset/")
        print(f"  ├── train/")
        print(f"  │   ├── fake/")
        print(f"  │   └── real/")
        print(f"  └── test/")
        print(f"      ├── fake/")
        print(f"      └── real/")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()