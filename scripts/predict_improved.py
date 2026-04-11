"""
Improved Prediction Script for Deepfake Detection

Uses the trained improved models to make predictions on individual images.
Supports both command-line usage and API-style predictions.
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.model_improved import create_improved_model


class ImprovedPredictor:
    """Wrapper for making predictions with the improved model."""
    
    def __init__(self, model_dir='models_improved', device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the predictor with trained models.
        
        Args:
            model_dir: Directory containing saved models
            device: Device to use ('cuda' or 'cpu')
        """
        self.device = device
        self.model = create_improved_model(use_ensemble=True, device=device)
        
        # Load trained models
        try:
            self.model.load(model_dir)
            print(f"✓ Models loaded from {model_dir}")
        except Exception as e:
            print(f"⚠ Warning: Could not load models: {e}")
        
        # Transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def predict_image(self, image_path):
        """
        Predict if an image is fake or real.
        
        Args:
            image_path: Path to image file
        
        Returns:
            dict: Prediction results with confidence scores
        """
        try:
            # Load and preprocess image
            img = Image.open(image_path).convert('RGB')
            tensor = self.transform(img).unsqueeze(0)
            
            # Make prediction
            tensor = tensor.to(self.device)
            pred_class, confidence = self.model.predict(tensor)
            
            pred_class = pred_class[0]
            confidence = confidence[0]
            
            result = {
                'image': os.path.basename(image_path),
                'prediction': 'FAKE' if pred_class == 1 else 'REAL',
                'confidence': float(confidence),
                'fake_probability': float(confidence) if pred_class == 1 else float(1 - confidence),
                'real_probability': float(1 - confidence) if pred_class == 1 else float(confidence),
                'is_fake': bool(pred_class == 1)
            }
            
            return result
        
        except Exception as e:
            return {
                'error': str(e),
                'image': image_path
            }
    
    def predict_batch(self, image_paths):
        """
        Predict on multiple images.
        
        Args:
            image_paths: List of image file paths
        
        Returns:
            list: List of prediction results
        """
        results = []
        for img_path in image_paths:
            results.append(self.predict_image(img_path))
        return results


def main():
    """Command-line interface for predictions."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Deepfake Detection Inference')
    parser.add_argument('image_path', help='Path to image file or directory')
    parser.add_argument('--model-dir', default='models_improved', help='Directory containing saved models')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', 
                       choices=['cuda', 'cpu'], help='Device to use')
    parser.add_argument('--json', action='store_true', help='Output results as JSON')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("🔍 DEEPFAKE DETECTION - INFERENCE")
    print("="*70 + "\n")
    
    # Initialize predictor
    predictor = ImprovedPredictor(model_dir=args.model_dir, device=args.device)
    
    # Handle directory or single file
    if os.path.isdir(args.image_path):
        print(f"📁 Processing directory: {args.image_path}\n")
        image_files = [
            os.path.join(args.image_path, f) 
            for f in os.listdir(args.image_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ]
        results = predictor.predict_batch(image_files)
    else:
        print(f"🖼️  Processing image: {args.image_path}\n")
        results = [predictor.predict_image(args.image_path)]
    
    # Display results
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            if 'error' in result:
                print(f"❌ {result['image']}: {result['error']}")
            else:
                status = "🚨 FAKE" if result['is_fake'] else "✅ REAL"
                print(f"{status} | {result['image']}")
                print(f"   Confidence: {result['confidence']*100:.1f}%")
                print(f"   Fake Probability: {result['fake_probability']*100:.1f}%")
                print(f"   Real Probability: {result['real_probability']*100:.1f}%\n")


if __name__ == '__main__':
    main()
