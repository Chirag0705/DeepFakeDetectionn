"""
Kaggle Dataset Downloader and Processor

This script:
1. Downloads the deepfake dataset from Kaggle
2. Cleans corrupted/invalid images
3. Splits data into train/test structure
4. Prepares for model training
"""

import os
import sys
import shutil
import subprocess
from pathlib import Path
from PIL import Image
import random


def check_kaggle_setup():
    """
    Check if Kaggle CLI is installed and configured.
    
    Returns:
        bool: True if kaggle is ready, False otherwise
    """
    try:
        result = subprocess.run(['kaggle', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ Kaggle CLI is installed")
            
            # Check if credentials are configured
            kaggle_config = Path.home() / '.kaggle' / 'kaggle.json'
            if kaggle_config.exists():
                print("✓ Kaggle credentials found")
                return True
            else:
                print("❌ Kaggle credentials not found")
                print("\nTo set up Kaggle API:")
                print("1. Go to https://www.kaggle.com/settings/account")
                print("2. Click 'Create New API Token'")
                print("3. Save kaggle.json to ~/.kaggle/kaggle.json")
                return False
    except FileNotFoundError:
        print("❌ Kaggle CLI not installed")
        print("\nTo install: pip install kaggle")
        return False


def download_dataset(dataset_name="manjilkarki/deepfake-and-real-images", output_dir="raw_data"):
    """
    Download dataset from Kaggle.
    
    Args:
        dataset_name: Kaggle dataset identifier
        output_dir: Directory to download to
    
    Returns:
        bool: True if successful
    """
    
    print("\n" + "="*60)
    print("📥 DOWNLOADING KAGGLE DATASET")
    print("="*60 + "\n")
    
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"📥 Downloading {dataset_name}...")
        print(f"📂 Saving to: {output_dir}\n")
        
        cmd = ['kaggle', 'datasets', 'download', '-d', dataset_name, '-p', output_dir, '--unzip']
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✓ Download completed!")
            return True
        else:
            print(f"❌ Download failed: {result.stderr}")
            return False
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def is_valid_image(image_path):
    """
    Check if image file is valid and readable.
    
    Args:
        image_path: Path to image file
    
    Returns:
        bool: True if valid image
    """
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def clean_images(source_dir, output_dir="cleaned_data"):
    """
    Clean dataset by removing corrupted/invalid images.
    
    Args:
        source_dir: Source dataset directory
        output_dir: Output directory for cleaned data
    
    Returns:
        dict: Statistics about cleaning
    """
    
    print("\n" + "="*60)
    print("🧹 CLEANING DATASET")
    print("="*60 + "\n")
    
    stats = {
        'total_files': 0,
        'valid_images': 0,
        'corrupted_images': 0,
        'other_files': 0
    }
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📂 Source: {source_dir}")
    print(f"📂 Output: {output_dir}\n")
    
    # Walk through all files
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            file_path = os.path.join(root, file)
            stats['total_files'] += 1
            
            # Check if it's an image
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
                if is_valid_image(file_path):
                    # Create corresponding output structure
                    rel_path = os.path.relpath(file_path, source_dir)
                    output_path = os.path.join(output_dir, rel_path)
                    os.makedirs(os.path.dirname(output_path), exist_ok=True)
                    
                    # Copy valid image
                    shutil.copy2(file_path, output_path)
                    stats['valid_images'] += 1
                    print(f"✓ {rel_path}")
                else:
                    stats['corrupted_images'] += 1
                    print(f"✗ Corrupted: {os.path.relpath(file_path, source_dir)}")
            else:
                stats['other_files'] += 1
    
    return stats


def organize_into_train_test(source_dir, output_dir="dataset", train_ratio=0.8):
    """
    Organize cleaned images into train/test structure with real/fake folders.
    
    Expected source structure:
    source/
    ├── real/
    │   ├── *.jpg
    └── fake/
        ├── *.jpg
    
    Creates:
    dataset/
    ├── train/
    │   ├── real/
    │   └── fake/
    └── test/
        ├── real/
        └── fake/
    
    Args:
        source_dir: Source directory with real/fake subdirectories
        output_dir: Output directory for train/test split
        train_ratio: Proportion for training (0-1)
    
    Returns:
        dict: Statistics about organization
    """
    
    print("\n" + "="*60)
    print("📊 ORGANIZING INTO TRAIN/TEST")
    print("="*60 + "\n")
    
    stats = {
        'train_real': 0,
        'train_fake': 0,
        'test_real': 0,
        'test_fake': 0
    }
    
    # Create directory structure
    dirs = [
        os.path.join(output_dir, 'train', 'real'),
        os.path.join(output_dir, 'train', 'fake'),
        os.path.join(output_dir, 'test', 'real'),
        os.path.join(output_dir, 'test', 'fake'),
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    # Process real and fake images
    for class_name in ['real', 'fake']:
        class_dir = os.path.join(source_dir, class_name)
        
        if not os.path.exists(class_dir):
            print(f"⚠️  Directory not found: {class_dir}")
            continue
        
        # Get all images
        image_files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))
        ]
        
        print(f"\n📁 Found {len(image_files)} {class_name} images")
        
        # Shuffle and split
        random.shuffle(image_files)
        split_idx = int(len(image_files) * train_ratio)
        
        train_files = image_files[:split_idx]
        test_files = image_files[split_idx:]
        
        # Copy to train
        for img_file in train_files:
            src = os.path.join(class_dir, img_file)
            dst = os.path.join(output_dir, 'train', class_name, img_file)
            shutil.copy2(src, dst)
        
        # Copy to test
        for img_file in test_files:
            src = os.path.join(class_dir, img_file)
            dst = os.path.join(output_dir, 'test', class_name, img_file)
            shutil.copy2(src, dst)
        
        # Update stats
        if class_name == 'real':
            stats['train_real'] = len(train_files)
            stats['test_real'] = len(test_files)
            print(f"  ✓ Train: {len(train_files)}")
            print(f"  ✓ Test:  {len(test_files)}")
        else:
            stats['train_fake'] = len(train_files)
            stats['test_fake'] = len(test_files)
            print(f"  ✓ Train: {len(train_files)}")
            print(f"  ✓ Test:  {len(test_files)}")
    
    return stats


def main():
    """
    Main pipeline: Download → Clean → Organize → Ready for Training
    """
    
    print("\n" + "="*70)
    print("🎯 DEEPFAKE DATASET KAGGLE PIPELINE")
    print("="*70)
    
    # Step 1: Check Kaggle setup
    print("\n" + "="*60)
    print("1️⃣  CHECKING KAGGLE SETUP")
    print("="*60)
    
    if not check_kaggle_setup():
        print("\n❌ Kaggle setup incomplete. Please configure and run again.")
        sys.exit(1)
    
    # Step 2: Download dataset
    if not download_dataset():
        print("\n❌ Dataset download failed.")
        sys.exit(1)
    
    # Step 3: Clean images
    print("\n" + "="*60)
    print("2️⃣  CLEANING IMAGES")
    print("="*60)
    
    clean_stats = clean_images("raw_data", "cleaned_data")
    print(f"\n📊 Cleaning Summary:")
    print(f"  Total files: {clean_stats['total_files']}")
    print(f"  Valid images: {clean_stats['valid_images']}")
    print(f"  Corrupted: {clean_stats['corrupted_images']}")
    print(f"  Other files: {clean_stats['other_files']}")
    
    # Step 4: Organize into train/test
    print("\n" + "="*60)
    print("3️⃣  ORGANIZING TRAIN/TEST SPLIT")
    print("="*60)
    
    # Find the main data directory (could be nested)
    data_dir = "cleaned_data"
    for item in os.listdir(data_dir):
        item_path = os.path.join(data_dir, item)
        if os.path.isdir(item_path) and item.lower() not in ['__pycache__']:
            # Check if it contains real/fake subdirs
            if any(os.path.isdir(os.path.join(item_path, d)) for d in ['real', 'fake']):
                data_dir = item_path
                break
    
    org_stats = organize_into_train_test(data_dir, "dataset")
    
    print(f"\n📊 Organization Summary:")
    print(f"  Training Real:  {org_stats['train_real']}")
    print(f"  Training Fake:  {org_stats['train_fake']}")
    print(f"  Testing Real:   {org_stats['test_real']}")
    print(f"  Testing Fake:   {org_stats['test_fake']}")
    
    total_train = org_stats['train_real'] + org_stats['train_fake']
    total_test = org_stats['test_real'] + org_stats['test_fake']
    
    print(f"\n  Total Training: {total_train}")
    print(f"  Total Testing:  {total_test}")
    print(f"  Grand Total:    {total_train + total_test}")
    
    # Summary
    print("\n" + "="*70)
    print("✅ DATASET READY FOR TRAINING!")
    print("="*70)
    print("\nNext step: Run training")
    print("  python scripts/train_model.py")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
