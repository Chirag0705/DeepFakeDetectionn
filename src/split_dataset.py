import os
import shutil
import random

SOURCE_DIR = "dataset/faces"
DEST_DIR = "dataset"

CLASSES = ["real", "fake"]

SPLITS = {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
}

def split_data():
    for cls in CLASSES:
        src_path = os.path.join(SOURCE_DIR, cls)
        images = os.listdir(src_path)

        random.shuffle(images)

        total = len(images)
        train_end = int(total * SPLITS["train"])
        val_end = train_end + int(total * SPLITS["val"])

        splits = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:]
        }

        for split_name, split_files in splits.items():
            dest_path = os.path.join(DEST_DIR, split_name, cls)
            os.makedirs(dest_path, exist_ok=True)

            print(f"{cls} → {split_name}: {len(split_files)} images")

            for file in split_files:
                src_file = os.path.join(src_path, file)
                dst_file = os.path.join(dest_path, file)

                shutil.copy(src_file, dst_file)

if __name__ == "__main__":
    split_data()