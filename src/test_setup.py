import torch
import cv2
from PIL import Image

print("Torch:", torch.__version__)
print("OpenCV:", cv2.__version__)

img = Image.new("RGB", (224,224))
print("PIL working:", img.size)