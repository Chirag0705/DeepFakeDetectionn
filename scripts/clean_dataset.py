import os
from PIL import Image

RAW_PATH = "dataset/raw"
CLEAN_PATH = "dataset/cleaned"

CLASSES = ["real", "fake"]

def clean_images():
    for cls in CLASSES:
        input_dir = os.path.join(RAW_PATH, cls)
        output_dir = os.path.join(CLEAN_PATH, cls)

        os.makedirs(output_dir, exist_ok=True)

        files = os.listdir(input_dir)
        print(f"\nProcessing {cls} → {len(files)} files")

        count = 0

        for i, file in enumerate(files):
            file_path = os.path.join(input_dir, file)

            try:
                with Image.open(file_path) as img:
                    img = img.convert("RGB")

                    save_path = os.path.join(output_dir, f"{cls}_{count}.jpg")
                    img.save(save_path)

                    count += 1

            
                if i % 500 == 0:
                    print(f"{cls}: processed {i}/{len(files)}")#allows for us too track the progress        

            except Exception as e:
                print(f"Skipping {file}: {e}")

        print(f"{cls} cleaned: {count} images")

if __name__ == "__main__":
    clean_images()