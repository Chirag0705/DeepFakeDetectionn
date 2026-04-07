"""
Improved Training Script for Deepfake Detection using Deep Learning

This script:
1. Loads training and validation datasets
2. Applies data augmentation for better generalization
3. Trains ensemble deep learning models
4. Evaluates performance on validation data
5. Saves the trained models

Expected improvement: +20-30% accuracy over HOG + Random Forest baseline
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm
from PIL import Image
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.model_improved import create_improved_model


class DeepfakeDataset(Dataset):
    """Custom PyTorch dataset for deepfake detection."""
    
    def __init__(self, image_paths, labels, transform=None):
        """
        Args:
            image_paths: List of image file paths
            labels: List of labels (0=Real, 1=Fake)
            transform: Torchvision transforms to apply
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            label = self.labels[idx]
            
            if self.transform:
                img = self.transform(img)
            else:
                # Default transform if none provided
                img = transforms.ToTensor()(img)
            
            return img, label
        except Exception as e:
            print(f"Warning: Could not load {self.image_paths[idx]}: {e}")
            # Return a dummy image to avoid breaking the loader
            return torch.randn(3, 224, 224), 0


def get_train_transform():
    """Get training data augmentation transforms."""
    return transforms.Compose([
        transforms.Resize((256, 256)),
        # Data augmentation to improve generalization
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_val_transform():
    """Get validation/test data transforms (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def load_dataset(data_dir):
    """
    Load dataset from directory structure.
    
    Expected structure:
    dataset/
    ├── train/
    │   ├── Real/
    │   └── Fake/
    ├── validation/
    │   ├── Real/
    │   └── Fake/
    └── test/
        ├── Real/
        └── Fake/
    """
    train_data = {'paths': [], 'labels': []}
    val_data = {'paths': [], 'labels': []}
    test_data = {'paths': [], 'labels': []}
    
    # Load training data
    print("📂 Loading training data...")
    for split, data_dict in [('train', train_data), ('validation', val_data), ('test', test_data)]:
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            print(f"⚠ {split} directory not found: {split_dir}")
            continue
        
        for label_idx, label_name in enumerate(['Real', 'Fake']):
            label_dir = os.path.join(split_dir, label_name)
            if os.path.exists(label_dir):
                for img_name in os.listdir(label_dir):
                    img_path = os.path.join(label_dir, img_name)
                    if os.path.isfile(img_path) and img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        data_dict['paths'].append(img_path)
                        data_dict['labels'].append(label_idx)
        
        count = len(data_dict['paths'])
        real_count = sum(1 for l in data_dict['labels'] if l == 0)
        fake_count = sum(1 for l in data_dict['labels'] if l == 1)
        print(f"  ✓ {split.capitalize()}: {count} images ({real_count} real, {fake_count} fake)")
    
    return np.array(train_data['paths']), np.array(train_data['labels']), \
           np.array(val_data['paths']), np.array(val_data['labels']), \
           np.array(test_data['paths']), np.array(test_data['labels'])


def train_epoch(model, train_loader, criterion, device, m_name=None):
    """Train for one epoch."""
    model.train_mode()
    total_loss = 0
    
    pbar = tqdm(train_loader, desc=f"Training{f' {m_name}' if m_name else ''}")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass through main model if ensemble
        if model.use_ensemble:
            for name, sub_model in model.models.items():
                optimizer = model.optimizers[name]
                optimizer.zero_grad()
                
                outputs = sub_model(images)
                loss = criterion(outputs, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sub_model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += loss.item()
        else:
            sub_model = model.models['resnet50']
            optimizer = model.optimizers['resnet50']
            optimizer.zero_grad()
            
            outputs = sub_model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sub_model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        pbar.set_postfix({'loss': total_loss / (pbar.n + 1)})
    
    return total_loss / len(train_loader)


def evaluate(model, val_loader, criterion, device):
    """Evaluate model on validation data."""
    model.eval_mode()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            
            # Get predictions from ensemble
            if model.use_ensemble:
                outputs_list = []
                losses = []
                
                for sub_model in model.models.values():
                    outputs = sub_model(images)
                    loss = criterion(outputs, labels)
                    outputs_list.append(torch.softmax(outputs, dim=1))
                    losses.append(loss.item())
                
                # Average predictions
                avg_outputs = torch.mean(torch.stack(outputs_list), dim=0)
                total_loss += np.mean(losses)
            else:
                outputs = model.models['resnet50'](images)
                avg_outputs = torch.softmax(outputs, dim=1)
                total_loss += criterion(outputs, labels).item()
            
            preds = torch.argmax(avg_outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    return {
        'loss': total_loss / len(val_loader),
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def main():
    """Main training pipeline with improved model."""
    
    # Configuration
    DATA_DIR = 'dataset'
    MODEL_SAVE_DIR = 'models_improved'
    BATCH_SIZE = 32
    EPOCHS = 20
    LEARNING_RATE = 1e-4
    USE_ENSEMBLE = True
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        print("\n" + "="*70)
        print("🚀 IMPROVED DEEPFAKE DETECTION MODEL - TRAINING PIPELINE")
        print("="*70 + "\n")
        
        # Step 1: Load dataset
        print("📂 LOADING DATASET")
        print("-"*70)
        train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = \
            load_dataset(DATA_DIR)
        
        if len(train_paths) == 0:
            print("❌ No training data found!")
            return
        
        # Step 2: Create data loaders
        print("\n📦 CREATING DATA LOADERS")
        print("-"*70)
        
        train_dataset = DeepfakeDataset(train_paths, train_labels, get_train_transform())
        val_dataset = DeepfakeDataset(val_paths, val_labels, get_val_transform())
        test_dataset = DeepfakeDataset(test_paths, test_labels, get_val_transform())
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        
        print(f"✓ Train loader: {len(train_loader)} batches")
        print(f"✓ Validation loader: {len(val_loader)} batches")
        print(f"✓ Test loader: {len(test_loader)} batches")
        
        # Step 3: Create model
        print("\n🧠 CREATING IMPROVED MODEL")
        print("-"*70)
        
        model = create_improved_model(use_ensemble=USE_ENSEMBLE, device=device)
        
        # Loss function with class weighting to handle imbalanced data
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.2], device=device))
        
        # Step 4: Training loop
        print("\n🎯 TRAINING")
        print("-"*70 + "\n")
        
        best_val_accuracy = 0
        patience = 5
        patience_counter = 0
        history = {'train_loss': [], 'val_metrics': []}
        
        for epoch in range(EPOCHS):
            print(f"\n{'─'*70}")
            print(f"Epoch {epoch+1}/{EPOCHS}")
            print(f"{'─'*70}")
            
            # Train
            train_loss = train_epoch(model, train_loader, criterion, device)
            history['train_loss'].append(float(train_loss))
            
            # Validate
            val_metrics = evaluate(model, val_loader, criterion, device)
            history['val_metrics'].append({k: float(v) for k, v in val_metrics.items()})
            
            print(f"\n📊 Train Loss: {train_loss:.4f}")
            print(f"📊 Val Accuracy:  {val_metrics['accuracy']*100:.2f}%")
            print(f"   Val Precision: {val_metrics['precision']*100:.2f}%")
            print(f"   Val Recall:    {val_metrics['recall']*100:.2f}%")
            print(f"   Val F1 Score:  {val_metrics['f1']:.4f}")
            
            # Update learning rates
            for scheduler in model.schedulers.values():
                scheduler.step(val_metrics['loss'])
            
            # Early stopping
            if val_metrics['accuracy'] > best_val_accuracy:
                best_val_accuracy = val_metrics['accuracy']
                patience_counter = 0
                model.save(MODEL_SAVE_DIR)
                print(f"💾 Best model saved! Accuracy: {best_val_accuracy*100:.2f}%")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n⚠️  Early stopping triggered after {patience} epochs without improvement")
                    break
        
        # Step 5: Evaluate on test set
        print("\n" + "="*70)
        print("📊 TEST SET EVALUATION")
        print("="*70 + "\n")
        
        test_metrics = evaluate(model, test_loader, criterion, device)
        
        print(f"Test Accuracy:  {test_metrics['accuracy']*100:.2f}%")
        print(f"Test Precision: {test_metrics['precision']*100:.2f}%")
        print(f"Test Recall:    {test_metrics['recall']*100:.2f}%")
        print(f"Test F1 Score:  {test_metrics['f1']:.4f}")
        
        # Get predictions for confusion matrix
        model.eval_mode()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                preds, _ = model.predict(images)
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())
        
        cm = confusion_matrix(all_labels, all_preds)
        print(f"\nConfusion Matrix:")
        print(f"  True Negatives (Real correctly classified):   {cm[0, 0]}")
        print(f"  False Positives (Real classified as Fake):    {cm[0, 1]}")
        print(f"  False Negatives (Fake classified as Real):    {cm[1, 0]}")
        print(f"  True Positives (Fake correctly classified):   {cm[1, 1]}")
        
        # Save results
        results = {
            'test_accuracy': float(test_metrics['accuracy']),
            'test_precision': float(test_metrics['precision']),
            'test_recall': float(test_metrics['recall']),
            'test_f1': float(test_metrics['f1']),
            'best_val_accuracy': float(best_val_accuracy),
            'confusion_matrix': cm.tolist()
        }
        
        results_file = os.path.join(MODEL_SAVE_DIR, 'results.json')
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Training completed successfully!")
        print(f"📁 Models saved to: {MODEL_SAVE_DIR}")
        print(f"📄 Results saved to: {results_file}")
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
