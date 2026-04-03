"""
Prediction Script for Deepfake Detection - Works with optimized model

This script:
1. Loads a trained deepfake detection model
2. Takes an image path as input
3. Preprocesses and extracts HOG features from the image
4. Makes a prediction (Real or Fake)
5. Displays the result with confidence score
"""

import os
import sys
import cv2
import numpy as np
from skimage.feature import hog
import joblib


def extract_hog_features(image_path, image_size=(128, 128)):
    """Extract HOG features from a single image."""
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Convert to grayscale
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Resize to 128x128 (same as training)
        img_resized = cv2.resize(img_gray, image_size)
        
        # Extract HOG features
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
        raise RuntimeError(f"Error extracting features from {image_path}: {e}")


def main():
    """
    Main prediction pipeline.
    
    Usage:
        python scripts/predict.py <image_path> [model_path]
    
    Args (via command line):
        image_path: Path to the image to predict (required)
        model_path: Path to the saved model (default: 'deepfake_model_optimized.pkl')
    """
    
    # Default model path
    DEFAULT_MODEL_PATH = 'deepfake_model_optimized.pkl'
    
    # Check command line arguments
    if len(sys.argv) < 2:
        print("❌ Usage: python scripts/predict.py <image_path> [model_path]")
        print(f"\nExample: python scripts/predict.py test_image.jpg")
        print(f"Example: python scripts/predict.py test_image.jpg deepfake_model_optimized.pkl")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL_PATH
    
    try:
        # Load the trained model
        print(f"📦 Loading model from {model_path}...")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        model = joblib.load(model_path)
        print("✓ Model loaded successfully!")
        
        # Check if image exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Make prediction on the image
        print(f"\n🖼️  Preprocessing image: {image_path}")
        print("🤖 Running prediction...")
        
        # Extract HOG features
        features = extract_hog_features(image_path)
        
        # Reshape for sklearn (needs 2D array)
        features = features.reshape(1, -1)
        
        # Get prediction and probability
        prediction_class = model.predict(features)[0]
        prediction_proba = model.predict_proba(features)[0]
        
        # Map class to label
        label = 'Real' if prediction_class == 0 else 'Fake'
        confidence = max(prediction_proba) * 100
        
        # Display results
        print("\n" + "="*50)
        print("🎯 PREDICTION RESULT")
        print("="*50)
        print(f"\n🏷️  Prediction:  {label}")
        print(f"📊 Confidence:  {confidence:.2f}%")
        print(f"   Real prob:   {prediction_proba[0]*100:.2f}%")
        print(f"   Fake prob:   {prediction_proba[1]*100:.2f}%")
        print("\n" + "="*50)
        
        return 0
        
    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
