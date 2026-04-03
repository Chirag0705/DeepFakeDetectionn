"""
Batch Detection Script - Test multiple images at once

This script:
1. Scans a directory for images
2. Runs predictions on all images
3. Generates statistics (real vs fake count, confidence distribution)
4. Saves results to CSV
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from skimage.feature import hog
import joblib
from tqdm import tqdm
import csv
from datetime import datetime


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


def batch_predict(image_dir, model_path, output_csv=None):
    """
    Predict on all images in a directory.
    
    Args:
        image_dir: Path to directory containing images (can have subdirectories)
        model_path: Path to trained model
        output_csv: Optional CSV file to save results
    
    Returns:
        dict: Statistics and results
    """
    
    # Load model
    print(f"📦 Loading model from {model_path}...")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = joblib.load(model_path)
    print("✓ Model loaded successfully!\n")
    
    # Find all images
    print(f"🔍 Scanning for images in {image_dir}...")
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    image_paths = []
    
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            if file.lower().endswith(image_extensions):
                image_paths.append(os.path.join(root, file))
    
    if not image_paths:
        print(f"❌ No images found in {image_dir}")
        return None
    
    print(f"✓ Found {len(image_paths)} images\n")
    
    # Run predictions
    print("="*70)
    print("🤖 RUNNING BATCH PREDICTIONS")
    print("="*70 + "\n")
    
    results = []
    real_count = 0
    fake_count = 0
    confidence_scores = []
    
    for img_path in tqdm(image_paths, desc="Processing images"):
        try:
            # Extract features
            features = extract_hog_features(img_path)
            if features is None:
                continue
            
            features = features.reshape(1, -1)
            
            # Predict
            prediction_class = model.predict(features)[0]
            prediction_proba = model.predict_proba(features)[0]
            
            label = 'Real' if prediction_class == 0 else 'Fake'
            confidence = max(prediction_proba) * 100
            real_prob = prediction_proba[0] * 100
            fake_prob = prediction_proba[1] * 100
            
            results.append({
                'image_path': img_path,
                'prediction': label,
                'confidence': confidence,
                'real_prob': real_prob,
                'fake_prob': fake_prob
            })
            
            if label == 'Real':
                real_count += 1
            else:
                fake_count += 1
            
            confidence_scores.append(confidence)
            
        except Exception as e:
            continue
    
    # Generate statistics
    total = len(results)
    print("\n" + "="*70)
    print("📊 BATCH PREDICTION RESULTS")
    print("="*70)
    print(f"\n✓ Total images processed: {total}")
    print(f"✓ Detected as Real:       {real_count} ({real_count/total*100:.1f}%)")
    print(f"✓ Detected as Fake:       {fake_count} ({fake_count/total*100:.1f}%)")
    
    if confidence_scores:
        print(f"\n📈 Confidence Statistics:")
        print(f"   Average:   {np.mean(confidence_scores):.2f}%")
        print(f"   Min:       {np.min(confidence_scores):.2f}%")
        print(f"   Max:       {np.max(confidence_scores):.2f}%")
        print(f"   Std Dev:   {np.std(confidence_scores):.2f}%")
    
    # Save results to CSV
    if output_csv:
        print(f"\n💾 Saving results to {output_csv}...")
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['image_path', 'prediction', 'confidence', 'real_prob', 'fake_prob'])
            writer.writeheader()
            writer.writerows(results)
        print(f"✓ Results saved!")
    
    # Print sample results
    print("\n" + "="*70)
    print("📋 SAMPLE PREDICTIONS (first 10)")
    print("="*70)
    for i, result in enumerate(results[:10], 1):
        print(f"\n{i}. {Path(result['image_path']).name}")
        print(f"   → {result['prediction']} ({result['confidence']:.1f}%)")
    
    print("\n" + "="*70)
    
    return {
        'total': total,
        'real': real_count,
        'fake': fake_count,
        'results': results
    }


def main():
    """Main batch detection pipeline."""
    
    if len(sys.argv) < 2:
        print("❌ Usage: python scripts/batch_detect.py <image_directory> [model_path] [output_csv]")
        print("\nExamples:")
        print("  python scripts/batch_detect.py dataset/test")
        print("  python scripts/batch_detect.py dataset/test deepfake_model_optimized.pkl")
        print("  python scripts/batch_detect.py dataset/test deepfake_model_optimized.pkl results.csv")
        sys.exit(1)
    
    image_dir = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'deepfake_model_optimized.pkl'
    output_csv = sys.argv[3] if len(sys.argv) > 3 else f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    try:
        batch_predict(image_dir, model_path, output_csv)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
