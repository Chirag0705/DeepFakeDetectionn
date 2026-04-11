import os
import shutil
import random

base_dir = "dataset/cleaned"
train_dir = "dataset/train"
val_dir = "dataset/val"
test_dir = "dataset/test"

for split in [train_dir, val_dir, test_dir]:
    for cls in ["real", "fake"]:
        os.makedirs(os.path.join(split, cls), exist_ok=True)

def split_data(class_name):
    src = os.path.join(base_dir, class_name)
    
    images = [img for img in os.listdir(src) if img.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)

    total = len(images)
    train_split = int(0.7 * total)
    val_split = int(0.85 * total)

    train_imgs = images[:train_split]
    val_imgs = images[train_split:val_split]
    test_imgs = images[val_split:]

    success_count = 0
    fail_count = 0

    def safe_copy(img_list, dest_dir):
        nonlocal success_count, fail_count
        for img in img_list:
            try:
                shutil.copy(
                    os.path.join(src, img),
                    os.path.join(dest_dir, img)  # ✅ dest_dir already has class_name in it
                )
                success_count += 1
            except Exception as e:
                print(f"⚠️ Skipped: {img} — {e}")
                fail_count += 1

    print(f"\n📂 Processing class: {class_name}")
    print(f"Total images found: {total}")

    # ✅ Pass the full path including class_name here
    safe_copy(train_imgs, os.path.join(train_dir, class_name))
    safe_copy(val_imgs,   os.path.join(val_dir,   class_name))
    safe_copy(test_imgs,  os.path.join(test_dir,  class_name))

    print(f"✅ Successfully copied: {success_count}")
    print(f"❌ Failed/skipped: {fail_count}")

for cls in ["real", "fake"]:
    split_data(cls)

print("\n✅ Dataset split completed successfully!")