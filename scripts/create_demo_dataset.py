"""
Demo Dataset Generator

Creates a small dataset with synthetic images for testing the model.
This is just for demonstration and testing purposes.

Dataset structure created:
  dataset/
  ├── train/
  │   ├── real/      (5 sample images)
  │   └── fake/      (5 sample images)
  └── test/
      ├── real/      (3 sample images)
      └── fake/      (3 sample images)
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random


def create_sample_image(width=224, height=224, label="real", img_num=0):
    """
    Create a synthetic sample image.
    
    Args:
        width, height: Image dimensions
        label: "real" or "fake" 
        img_num: Image number for variation
    
    Returns:
        PIL Image object
    """
    
    # Create image with random background
    if label == "real":
        # Real images: warm tones (orange/brown background)
        bg_color = (
            random.randint(100, 150),  # R
            random.randint(80, 120),   # G
            random.randint(60, 100)    # B
        )
    else:
        # Fake images: cool tones (blue/purple background)
        bg_color = (
            random.randint(60, 100),   # R
            random.randint(80, 120),   # G
            random.randint(120, 150)   # B
        )
    
    # Create image
    img = Image.new('RGB', (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    
    # Draw some random shapes to mimic image features
    for _ in range(random.randint(10, 20)):
        x1 = random.randint(0, width)
        y1 = random.randint(0, height)
        x2 = x1 + random.randint(10, 50)
        y2 = y1 + random.randint(10, 50)
        
        color = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255)
        )
        
        # Draw circle or rectangle
        if random.choice([True, False]):
            draw.ellipse([x1, y1, x2, y2], fill=color, outline=color)
        else:
            draw.rectangle([x1, y1, x2, y2], fill=color, outline=color)
    
    # Add label text
    try:
        text = f"{label.upper()} {img_num}"
        draw.text((10, 10), text, fill=(255, 255, 255))
    except:
        pass  # Skip text if font not available
    
    return img


def create_demo_dataset(dataset_dir="dataset", num_train=10, num_test=6):
    """
    Create a demo dataset for testing.
    
    Args:
        dataset_dir: Root directory for dataset
        num_train: Number of training images per class
        num_test: Number of test images per class
    """
    
    print("🎨 Creating demo dataset...\n")
    
    # Create directory structure
    dirs = [
        os.path.join(dataset_dir, "train", "real"),
        os.path.join(dataset_dir, "train", "fake"),
        os.path.join(dataset_dir, "test", "real"),
        os.path.join(dataset_dir, "test", "fake"),
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✓ Created: {dir_path}")
    
    print("\n📸 Generating training images...")
    
    # Generate training data
    for i in range(num_train):
        # Real images
        img = create_sample_image(label="real", img_num=i+1)
        path = os.path.join(dataset_dir, "train", "real", f"real_{i+1:03d}.jpg")
        img.save(path)
        print(f"  ✓ {path}")
        
        # Fake images
        img = create_sample_image(label="fake", img_num=i+1)
        path = os.path.join(dataset_dir, "train", "fake", f"fake_{i+1:03d}.jpg")
        img.save(path)
        print(f"  ✓ {path}")
    
    print("\n📸 Generating test images...")
    
    # Generate test data
    for i in range(num_test):
        # Real images
        img = create_sample_image(label="real", img_num=i+1)
        path = os.path.join(dataset_dir, "test", "real", f"test_real_{i+1:03d}.jpg")
        img.save(path)
        print(f"  ✓ {path}")
        
        # Fake images
        img = create_sample_image(label="fake", img_num=i+1)
        path = os.path.join(dataset_dir, "test", "fake", f"test_fake_{i+1:03d}.jpg")
        img.save(path)
        print(f"  ✓ {path}")
    
    print("\n" + "="*60)
    print("✅ Demo dataset created successfully!")
    print("="*60)
    print(f"Total training images: {num_train * 2}")
    print(f"Total test images: {num_test * 2}")
    print(f"Total images: {(num_train + num_test) * 2}")
    print("\nDataset location: ./dataset/")
    print("\nYou can now run training:")
    print("  python scripts/train_model.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    create_demo_dataset()
