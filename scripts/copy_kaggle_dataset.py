"""
Copy and Process Kaggle Dataset

Copies the downloaded Kaggle dataset to the project directory
and prepares it for training.
"""

import os
import shutil
from pathlib import Path

def copy_kaggle_dataset():
    """
    Copy Kaggle dataset from cache to project folder.
    """
    
    print("\n" + "="*70)
    print("📋 COPYING KAGGLE DATASET TO PROJECT")
    print("="*70 + "\n")
    
    # Source paths
    kaggle_cache = Path.home() / ".cache" / "kagglehub" / "datasets" / "manjilkarki" / "deepfake-and-real-images" / "versions" / "1" / "Dataset"
    
    # Destination paths
    project_root = Path.cwd()
    dataset_dir = project_root / "dataset"
    
    print(f"📂 Source: {kaggle_cache}")
    print(f"📂 Destination: {dataset_dir}\n")
    
    # Check if source exists
    if not kaggle_cache.exists():
        print(f"❌ Source dataset not found at: {kaggle_cache}")
        return False
    
    # Create dataset directory
    dataset_dir.mkdir(exist_ok=True)
    
    # Copy Train data
    print("📥 Copying TRAIN data...")
    train_src = kaggle_cache / "Train"
    train_dst = dataset_dir / "train"
    
    if train_src.exists():
        if train_dst.exists():
            shutil.rmtree(train_dst)
        shutil.copytree(train_src, train_dst)
        
        # Count images
        real_count = len(list((train_dst / "Real").glob("*")))
        fake_count = len(list((train_dst / "Fake").glob("*")))
        print(f"  ✓ Real images: {real_count}")
        print(f"  ✓ Fake images: {fake_count}")
        print(f"  ✓ Total: {real_count + fake_count}\n")
    
    # Copy Test data
    print("📥 Copying TEST data...")
    test_src = kaggle_cache / "Test"
    test_dst = dataset_dir / "test"
    
    if test_src.exists():
        if test_dst.exists():
            shutil.rmtree(test_dst)
        shutil.copytree(test_src, test_dst)
        
        # Rename Real -> real, Fake -> fake for consistency
        for old_name in ["Real", "Fake"]:
            old_path = test_dst / old_name
            new_path = test_dst / old_name.lower()
            if old_path.exists() and not new_path.exists():
                old_path.rename(new_path)
        
        # Count images
        real_count = len(list((test_dst / "real").glob("*")))
        fake_count = len(list((test_dst / "fake").glob("*")))
        print(f"  ✓ Real images: {real_count}")
        print(f"  ✓ Fake images: {fake_count}")
        print(f"  ✓ Total: {real_count + fake_count}\n")
    
    # Rename Real -> real, Fake -> fake for consistency in train folder too
    for old_name in ["Real", "Fake"]:
        old_path = train_dst / old_name
        new_path = train_dst / old_name.lower()
        if old_path.exists() and not new_path.exists():
            old_path.rename(new_path)
    
    # Copy Validation as additional test data (optional)
    print("📥 Copying VALIDATION data (as test supplement)...")
    val_src = kaggle_cache / "Validation"
    val_dst = dataset_dir / "validation"
    
    if val_src.exists():
        if val_dst.exists():
            shutil.rmtree(val_dst)
        shutil.copytree(val_src, val_dst)
        
        # Rename Real -> real, Fake -> fake
        for old_name in ["Real", "Fake"]:
            old_path = val_dst / old_name
            new_path = val_dst / old_name.lower()
            if old_path.exists() and not new_path.exists():
                old_path.rename(new_path)
        
        real_count = len(list((val_dst / "real").glob("*")))
        fake_count = len(list((val_dst / "fake").glob("*")))
        print(f"  ✓ Real images: {real_count}")
        print(f"  ✓ Fake images: {fake_count}")
        print(f"  ✓ Total: {real_count + fake_count}\n")
    
    print("="*70)
    print("✅ DATASET COPIED SUCCESSFULLY!")
    print("="*70)
    
    # Summary
    total_train_real = len(list((train_dst / "real").glob("*")))
    total_train_fake = len(list((train_dst / "fake").glob("*")))
    total_test_real = len(list((test_dst / "real").glob("*")))
    total_test_fake = len(list((test_dst / "fake").glob("*")))
    
    print(f"\n📊 DATASET SUMMARY:")
    print(f"  Training: {total_train_real + total_train_fake} images ({total_train_real} real, {total_train_fake} fake)")
    print(f"  Testing:  {total_test_real + total_test_fake} images ({total_test_real} real, {total_test_fake} fake)")
    print(f"  TOTAL:    {total_train_real + total_train_fake + total_test_real + total_test_fake} images\n")
    
    print("Next step: Run training")
    print("  python scripts/train_model.py")
    print("="*70 + "\n")
    
    return True


if __name__ == "__main__":
    copy_kaggle_dataset()
