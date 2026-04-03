"""
Validation Testing Script - Evaluate model on validation set

This script:
1. Loads all validation images
2. Runs predictions
3. Generates detailed metrics (accuracy, precision, recall, F1, confusion matrix)
4. Creates visualization of results
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from skimage.feature import hog
import joblib
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import csv


def extract_hog_features(image_path, image_size=(128, 128)):
    """Extract HOG features from a single image."""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_resized = cv2.resize(img_gray, image_size)
        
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
        return None


def load_validation_dataset(validation_dir):
    """Load all validation images with labels."""
    print(f"📁 Loading validation dataset from {validation_dir}...")
    
    image_paths = []
    labels = []
    
    # Load real images (label = 0)
    real_dir = os.path.join(validation_dir, 'real')
    if os.path.exists(real_dir):
        for img_name in os.listdir(real_dir):
            img_path = os.path.join(real_dir, img_name)
            if os.path.isfile(img_path) and img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_paths.append(img_path)
                labels.append(0)
    
    # Load fake images (label = 1)
    fake_dir = os.path.join(validation_dir, 'fake')
    if os.path.exists(fake_dir):
        for img_name in os.listdir(fake_dir):
            img_path = os.path.join(fake_dir, img_name)
            if os.path.isfile(img_path) and img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_paths.append(img_path)
                labels.append(1)
    
    real_count = sum(1 for l in labels if l == 0)
    fake_count = sum(1 for l in labels if l == 1)
    
    print(f"✓ Loaded {len(image_paths)} validation images:")
    print(f"  - Real: {real_count}")
    print(f"  - Fake: {fake_count}\n")
    
    return np.array(image_paths), np.array(labels)


def validate_model(validation_dir, model_path, output_csv=None):
    """
    Validate model on validation set.
    
    Args:
        validation_dir: Path to validation directory
        model_path: Path to trained model
        output_csv: Optional CSV file to save detailed results
    
    Returns:
        dict: Validation metrics
    """
    
    # Load model
    print(f"📦 Loading model from {model_path}...")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = joblib.load(model_path)
    print("✓ Model loaded successfully!\n")
    
    # Load validation dataset
    image_paths, true_labels = load_validation_dataset(validation_dir)
    
    if len(image_paths) == 0:
        print("❌ No validation images found!")
        return None
    
    # Run predictions
    print("="*70)
    print("🤖 VALIDATING MODEL ON VALIDATION SET")
    print("="*70 + "\n")
    
    predictions = []
    probabilities_fake = []
    valid_indices = []
    
    print("🔍 Running predictions...")
    for idx, img_path in enumerate(tqdm(image_paths, desc="Processing validation images")):
        try:
            features = extract_hog_features(img_path)
            if features is None:
                continue
            
            features = features.reshape(1, -1)
            
            pred_class = model.predict(features)[0]
            pred_proba = model.predict_proba(features)[0]
            
            predictions.append(pred_class)
            probabilities_fake.append(pred_proba[1])  # Probability of being fake
            valid_indices.append(idx)
            
        except Exception as e:
            continue
    
    if not predictions:
        print("❌ Failed to process any validation images!")
        return None
    
    predictions = np.array(predictions)
    probabilities_fake = np.array(probabilities_fake)
    valid_labels = true_labels[valid_indices]
    
    # Calculate metrics
    accuracy = accuracy_score(valid_labels, predictions)
    precision = precision_score(valid_labels, predictions, zero_division=0)
    recall = recall_score(valid_labels, predictions, zero_division=0)
    f1 = f1_score(valid_labels, predictions, zero_division=0)
    cm = confusion_matrix(valid_labels, predictions)
    
    # Print detailed results
    print("\n" + "="*70)
    print("📊 VALIDATION METRICS")
    print("="*70)
    
    print(f"\n✓ Total validation images: {len(valid_labels)}")
    print(f"✓ Successfully processed:  {len(predictions)}")
    print(f"✓ Accuracy:   {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"✓ Precision:  {precision:.4f} ({precision*100:.2f}%)")
    print(f"✓ Recall:     {recall:.4f} ({recall*100:.2f}%)")
    print(f"✓ F1-Score:   {f1:.4f} ({f1*100:.2f}%)")
    
    # Confusion matrix
    print(f"\n📈 Confusion Matrix:")
    print(f"   Predicted:  Real  Fake")
    print(f"   Real:       {cm[0][0]:5d} {cm[0][1]:5d}")
    print(f"   Fake:       {cm[1][0]:5d} {cm[1][1]:5d}")
    
    # Classification breakdown
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    
    print(f"\n🎯 Classification Breakdown:")
    print(f"   True Negatives (Real→Real):   {tn} ({tn/(tn+fp)*100 if (tn+fp) > 0 else 0:.1f}% of predicted Real)")
    print(f"   False Positives (Real→Fake):  {fp} ({fp/(tn+fp)*100 if (tn+fp) > 0 else 0:.1f}% of predicted Real)")
    print(f"   False Negatives (Fake→Real):  {fn} ({fn/(fn+tp)*100 if (fn+tp) > 0 else 0:.1f}% of predicted Fake)")
    print(f"   True Positives (Fake→Fake):   {tp} ({tp/(fn+tp)*100 if (fn+tp) > 0 else 0:.1f}% of predicted Fake)")
    
    # Sensitivity and Specificity
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"\n📋 Additional Metrics:")
    print(f"   Sensitivity (True Positive Rate):  {sensitivity:.4f} ({sensitivity*100:.2f}%)")
    print(f"   Specificity (True Negative Rate):  {specificity:.4f} ({specificity*100:.2f}%)")
    
    # Save detailed results to CSV
    if output_csv:
        print(f"\n💾 Saving detailed results to {output_csv}...")
        results = []
        for idx, (true_label, pred, prob) in enumerate(zip(valid_labels, predictions, probabilities_fake)):
            results.append({
                'image_path': image_paths[valid_indices[idx]],
                'true_label': 'Real' if true_label == 0 else 'Fake',
                'predicted_label': 'Real' if pred == 0 else 'Fake',
                'fake_probability': prob,
                'correct': 'Yes' if true_label == pred else 'No'
            })
        
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['image_path', 'true_label', 'predicted_label', 'fake_probability', 'correct'])
            writer.writeheader()
            writer.writerows(results)
        print(f"✓ Results saved!")
    
    print("\n" + "="*70)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'total': len(valid_labels),
        'predictions': predictions,
        'true_labels': valid_labels
    }


def main():
    """Main validation pipeline."""
    
    if len(sys.argv) < 2:
        print("❌ Usage: python scripts/validate_model.py <validation_directory> [model_path] [output_csv]")
        print("\nExamples:")
        print("  python scripts/validate_model.py dataset/validation")
        print("  python scripts/validate_model.py dataset/validation deepfake_model_optimized.pkl")
        print("  python scripts/validate_model.py dataset/validation deepfake_model_optimized.pkl validation_results.csv")
        sys.exit(1)
    
    validation_dir = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'deepfake_model_optimized.pkl'
    output_csv = sys.argv[3] if len(sys.argv) > 3 else 'validation_results.csv'
    
    try:
        validate_model(validation_dir, model_path, output_csv)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
