"""
Prediction Script for Deepfake Detection Model using scikit-learn

This script:
1. Loads a trained deepfake detection model
2. Takes an image path as input
3. Preprocesses and extracts features from the image
4. Makes a prediction (Real or Fake)
5. Displays the result with confidence score
"""

import os
import sys

# Add src to path so we can import the model module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.model import DeepfakeDetectionModel


def main():
    """
    Main prediction pipeline.
    
    Usage:
        python scripts/predict.py <image_path> [model_path]
    
    Args (via command line):
        image_path: Path to the image to predict (required)
        model_path: Path to the saved model (default: 'deepfake_model.pkl')
    """
    
    # Default model path
    DEFAULT_MODEL_PATH = 'deepfake_model.pkl'
    
    # Check command line arguments
    if len(sys.argv) < 2:
        print("❌ Usage: python scripts/predict.py <image_path> [model_path]")
        print(f"\nExample: python scripts/predict.py test_image.jpg")
        print(f"Example: python scripts/predict.py test_image.jpg {DEFAULT_MODEL_PATH}")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL_PATH
    
    try:
        # Load the trained model
        print(f"📦 Loading model from {model_path}...")
        model = DeepfakeDetectionModel.load(model_path)
        print("✓ Model loaded successfully!")
        
        # Check if image exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Make prediction on the image
        print(f"\n🖼️  Preprocessing image: {image_path}")
        print("🤖 Running prediction...")
        
        raw_score = model.predict_single(image_path)
        
        # Convert raw score to label and confidence
        # Score < 0.5 = Real, Score >= 0.5 = Fake
        if raw_score < 0.5:
            prediction = 'Real'
            confidence = (1 - raw_score) * 100  # Convert to percentage
        else:
            prediction = 'Fake'
            confidence = raw_score * 100  # Convert to percentage
        
        # Display results
        print(f"\n{'='*60}")
        print("📋 PREDICTION RESULTS")
        print(f"{'='*60}")
        print(f"Image: {image_path}")
        print(f"Prediction: {prediction}")
        print(f"Confidence: {confidence:.2f}%")
        print(f"Raw Score: {raw_score:.4f}")
        print(f"{'='*60}\n")
        
        # Interpretation guide
        print("📊 Interpretation Guide:")
        print(f"  • Raw Score 0.0-0.5: Likely REAL (confidence: 50%-100%)")
        print(f"  • Raw Score 0.5-1.0: Likely FAKE (confidence: 0%-50%)")
        print()
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
