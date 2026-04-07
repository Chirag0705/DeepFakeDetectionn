"""
Improved Deep Learning Model for Deepfake Detection using Transfer Learning

This module uses pre-trained deep neural networks for better accuracy.
Features:
    - Transfer learning with ResNet50 and EfficientNet-B4
    - Ensemble voting for robust predictions
    - Batch normalization and dropout for regularization
    - PyTorch-based efficient implementation
    - GPU support when available
"""

import torch
import torch.nn as nn
from torchvision import models
import numpy as np
import pickle
import os
from pathlib import Path


class DeepfakeDetectionModelImproved:
    """
    Improved deep learning model for deepfake detection using ensemble methods.
    
    Architecture:
        1. ResNet50 backbone (pre-trained on ImageNet)
        2. EfficientNet-B4 backbone (pre-trained on ImageNet)
        3. Custom classification heads with dropout regularization
        4. Ensemble voting for final predictions
    
    Advantages:
        - Transfer learning from millions of images
        - Can run on GPU or CPU
        - Much better feature extraction than HOG
        - Ensemble voting improves robustness
        - Regularization prevents overfitting
    """
    
    def __init__(self, use_ensemble=True, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the improved deepfake detection model.
        
        Args:
            use_ensemble (bool): Use ensemble of models for better accuracy
            device (str): 'cuda' for GPU or 'cpu' for CPU
        """
        self.device = device
        self.use_ensemble = use_ensemble
        self.models = {}
        self.optimizers = {}
        self.schedulers = {}
        
        print(f"🎯 Using device: {device}")
        
        if use_ensemble:
            self._init_resnet50()
            self._init_efficientnet()
        else:
            self._init_resnet50()
    
    def _init_resnet50(self):
        """Initialize ResNet50 model with custom classification head."""
        print("📦 Loading ResNet50 with pre-trained weights...")
        
        # Load pre-trained ResNet50
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        
        # Freeze early layers for transfer learning
        for param in list(resnet.parameters())[:-4]:
            param.requires_grad = False
        
        # Replace final classification layer
        num_ftrs = resnet.fc.in_features
        resnet.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)  # 2 classes: Real (0) and Fake (1)
        )
        
        resnet = resnet.to(self.device)
        self.models['resnet50'] = resnet
        
        # Setup optimizer with lower learning rate for transfer learning
        self.optimizers['resnet50'] = torch.optim.Adam(
            filter(lambda p: p.requires_grad, resnet.parameters()),
            lr=1e-4,
            weight_decay=1e-5
        )
        
        # Learning rate scheduler for better convergence
        self.schedulers['resnet50'] = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizers['resnet50'],
            mode='min',
            factor=0.5,
            patience=3,
            verbose=True
        )
        
        print("✓ ResNet50 initialized")
    
    def _init_efficientnet(self):
        """Initialize EfficientNet-B4 model with custom classification head."""
        print("📦 Loading EfficientNet-B4 with pre-trained weights...")
        
        # Load pre-trained EfficientNet-B4
        efficientnet = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
        
        # Freeze early layers for transfer learning
        for param in list(efficientnet.parameters())[:-6]:
            param.requires_grad = False
        
        # Replace final classification layer
        num_ftrs = efficientnet.classifier[-1].in_features
        efficientnet.classifier = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)  # 2 classes: Real (0) and Fake (1)
        )
        
        efficientnet = efficientnet.to(self.device)
        self.models['efficientnet'] = efficientnet
        
        # Setup optimizer
        self.optimizers['efficientnet'] = torch.optim.Adam(
            filter(lambda p: p.requires_grad, efficientnet.parameters()),
            lr=1e-4,
            weight_decay=1e-5
        )
        
        # Learning rate scheduler
        self.schedulers['efficientnet'] = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizers['efficientnet'],
            mode='min',
            factor=0.5,
            patience=3,
            verbose=True
        )
        
        print("✓ EfficientNet-B4 initialized")
    
    def extract_features(self, tensor):
        """
        Extract features using all models.
        
        Args:
            tensor: Input image tensor
        
        Returns:
            dict: Features from each model
        """
        if self.use_ensemble:
            features = {}
            for name, model in self.models.items():
                with torch.no_grad():
                    output = model(tensor)
                features[name] = output.cpu().numpy()
            return features
        else:
            with torch.no_grad():
                output = self.models['resnet50'](tensor)
            return {'resnet50': output.cpu().numpy()}
    
    def predict(self, tensor):
        """
        Make prediction on input tensor.
        
        Args:
            tensor: Input image tensor (batch or single image)
        
        Returns:
            tuple: (predicted_classes, confidence_scores)
        """
        if len(tensor.shape) == 3:
            tensor = tensor.unsqueeze(0)  # Add batch dimension
        
        tensor = tensor.to(self.device)
        
        if self.use_ensemble:
            predictions = []
            for model in self.models.values():
                model.eval()
                with torch.no_grad():
                    output = model(tensor)
                    probs = torch.softmax(output, dim=1)
                    predictions.append(probs.cpu().numpy())
            
            # Average probabilities from all models
            avg_probs = np.mean(predictions, axis=0)
            predicted_classes = np.argmax(avg_probs, axis=1)
            confidence = np.max(avg_probs, axis=1)
        else:
            model = self.models['resnet50']
            model.eval()
            with torch.no_grad():
                output = model(tensor)
                probs = torch.softmax(output, dim=1)
                probs_np = probs.cpu().numpy()
            
            predicted_classes = np.argmax(probs_np, axis=1)
            confidence = np.max(probs_np, axis=1)
        
        return predicted_classes, confidence
    
    def train_mode(self):
        """Set models to training mode."""
        for model in self.models.values():
            model.train()
    
    def eval_mode(self):
        """Set models to evaluation mode."""
        for model in self.models.values():
            model.eval()
    
    def save(self, path):
        """
        Save all models to disk.
        
        Args:
            path (str): Directory to save models
        """
        Path(path).mkdir(parents=True, exist_ok=True)
        
        for name, model in self.models.items():
            model_path = os.path.join(path, f'{name}_model.pt')
            torch.save(model.state_dict(), model_path)
            print(f"✓ Saved {name} to {model_path}")
    
    def load(self, path):
        """
        Load all models from disk.
        
        Args:
            path (str): Directory containing saved models
        """
        for name, model in self.models.items():
            model_path = os.path.join(path, f'{name}_model.pt')
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"✓ Loaded {name} from {model_path}")
            else:
                print(f"⚠ Model file not found: {model_path}")


def create_improved_model(use_ensemble=True, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Factory function to create an improved deepfake detection model.
    
    Args:
        use_ensemble (bool): Use ensemble of models
        device (str): Device to use ('cuda' or 'cpu')
    
    Returns:
        DeepfakeDetectionModelImproved: Initialized model
    """
    return DeepfakeDetectionModelImproved(use_ensemble=use_ensemble, device=device)
