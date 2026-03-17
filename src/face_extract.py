import os
from PIL import Image
from facenet_pytorch import MTCNN
import torch

# Setup device (GPU if available, else CPU)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Initialize face detector
mtcnn = MTCNN(keep_all=False, device=device)

INPUT_PATH = "dataset/cleaned"
OUTPUT_PATH = "dataset/faces"

CLASSES = ["real", "fake"]

def extract_faces():
    for cls in CLASSES:
        input_dir = os.path.join(INPUT_PATH, cls)
        output_dir = os.path.join(OUTPUT_PATH, cls)

        os.makedirs(output_dir, exist_ok=True)

        count = 0

        for file in os.listdir(input_dir):
            file_path = os.path.join(input_dir, file)

            try:
                img = Image.open(file_path).convert("RGB")

                # Detect face
                face = mtcnn(img)

                if face is not None:
                    # Convert tensor to image
                    face_img = face.permute(1, 2, 0).byte().numpy()
                    face_img = Image.fromarray(face_img)

                    save_path = os.path.join(output_dir, f"{cls}_{count}.jpg")
                    face_img.save(save_path)

                    count += 1

            except Exception as e:
                print(f"Skipping {file}: {e}")

        print(f"{cls} faces extracted: {count}")

if __name__ == "__main__":
    extract_faces()