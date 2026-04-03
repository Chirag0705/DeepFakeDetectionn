"""
Machine Learning Model for Deepfake Detection using scikit-learn

This module defines a binary classification model for deepfake detection.
Uses Random Forest classifier with HOG (Histogram of Oriented Gradients)
features extracted from images. This approach doesn't require GPU and avoids
DLL dependency issues.

Features:
    - HOG feature extraction from images
    - Random Forest classifier
    - Simple pickle-based model saving
    - No GPU/DLL dependencies
"""

import numpy as np
import pickle
import joblib
from sklearn.ensemble import RandomForestClassifier
from skimage.feature import hog
from skimage import io, transform
import os


class DeepfakeDetectionModel:
    """
    Machine Learning Model for Deepfake Detection using scikit-learn.
    
    Architecture:
        1. Extract HOG (Histogram of Oriented Gradients) features from image
        2. Feed features to Random Forest classifier
        3. Output probability of being fake (0=Real, 1=Fake)
    
    Advantages:
        - No GPU required
        - No DLL dependencies
        - Fast training and inference
        - Interpretable feature extraction
    """
    
    def __init__(self, n_estimators=100):
        """
        Initialize the deepfake detection model.
        
        Args:
            n_estimators (int): Number of trees in the random forest. Default: 100
        """
        # Random Forest classifier with 100 decision trees
        # Each tree learns different patterns in the HOG features
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,      # Number of trees
            max_depth=15,                    # Maximum tree depth (prevents overfitting)
            random_state=42,                 # Seed for reproducibility
            n_jobs=-1,                       # Use all available CPU cores
            verbose=1
        )
        
        # HOG feature extraction parameters
        self.hog_params = {
            'orientations': 9,               # Number of orientation bins
            'pixels_per_cell': (8, 8),       # Size of cells
            'cells_per_block': (2, 2),       # Number of cells per block
            'block_norm': 'L2-Hys'           # Block normalization method
        }
        
        # Image resize size
        self.img_size = (224, 224)
    
    def extract_features(self, image_path):
        """
        Extract HOG features from an image.
        
        Args:
            image_path (str): Path to image file
        
        Returns:
            np.ndarray: HOG feature vector
        """
        # Read image
        img = io.imread(image_path)
        
        # Convert to grayscale if color image
        if len(img.shape) == 3:
            from skimage.color import rgb2gray
            img = rgb2gray(img)
        
        # Resize to fixed size
        img = transform.resize(img, self.img_size, preserve_range=True)
        
        # Normalize pixel values to 0-1 range
        img = img / 255.0 if img.max() > 1 else img
        
        # Extract HOG features
        features, _ = hog(
            img,
            orientations=self.hog_params['orientations'],
            pixels_per_cell=self.hog_params['pixels_per_cell'],
            cells_per_block=self.hog_params['cells_per_block'],
            block_norm=self.hog_params['block_norm'],
            visualize=True
        )
        
        return features
    
    def extract_batch_features(self, image_paths):
        """
        Extract HOG features from multiple images.
        
        Args:
            image_paths (list): List of image file paths
        
        Returns:
            np.ndarray: Array of feature vectors (n_samples, n_features)
        """
        features_list = []
        
        for img_path in image_paths:
            try:
                features = self.extract_features(img_path)
                features_list.append(features)
            except Exception as e:
                print(f"Warning: Could not process {img_path}: {e}")
                continue
        
        return np.array(features_list)
    
    def train(self, X_train, y_train):
        """
        Train the Random Forest classifier.
        
        Args:
            X_train (np.ndarray): Training features (n_samples, n_features)
            y_train (np.ndarray): Training labels (0=Real, 1=Fake)
        """
        print("🚀 Training Random Forest classifier...")
        self.model.fit(X_train, y_train)
        print("✓ Training completed!")
    
    def predict(self, features):
        """
        Make predictions on features.
        
        Args:
            features (np.ndarray): Feature vector or array of features
        
        Returns:
            np.ndarray: Predicted probabilities for the positive class (Fake)
        """
        # Return probability of class 1 (Fake)
        return self.model.predict_proba(features)[:, 1]
    
    def predict_single(self, image_path):
        """
        Make prediction on a single image.
        
        Args:
            image_path (str): Path to image file
        
        Returns:
            float: Probability of being fake (0-1)
        """
        features = self.extract_features(image_path)
        # Add batch dimension
        features = features.reshape(1, -1)
        return self.predict(features)[0]
    
    def save(self, model_path):
        """
        Save the trained model to disk.
        
        Args:
            model_path (str): Path to save the model
        """
        joblib.dump(self, model_path)
        print(f"✓ Model saved to {model_path}")
    
    @staticmethod
    def load(model_path):
        """
        Load a trained model from disk.
        
        Args:
            model_path (str): Path to the saved model
        
        Returns:
            DeepfakeDetectionModel: Loaded model
        """
        return joblib.load(model_path)


def create_deepfake_model(n_estimators=100):
    """
    Creates and initializes the deepfake detection model.
    
    Args:
        n_estimators (int): Number of trees in Random Forest. Default: 100
    
    Returns:
        DeepfakeDetectionModel: Initialized model
    """
    return DeepfakeDetectionModel(n_estimators=n_estimators)


if __name__ == "__main__":
    # Simple test to verify model creation works
    print("🔨 Creating deepfake detection model...")
    
    # Create model
    model = create_deepfake_model()
    print("✓ Model created successfully!")
    
    # Print model info
    print("\nModel Information:")
    print(f"  - Algorithm: Random Forest Classifier")
    print(f"  - Number of trees: 100")
    print(f"  - Feature extraction: HOG (Histogram of Oriented Gradients)")
    print(f"  - Image size: (224, 224)")
    print(f"  - HOG orientations: 9")
    print(f"  - Pixels per cell: (8, 8)")
    print("\n✅ Model is ready for training!")
