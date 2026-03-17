from dataset_loader import DeepfakeDataset
from preprocess import transform
from torch.utils.data import DataLoader

dataset = DeepfakeDataset("dataset/train", transform=transform)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

images, labels = next(iter(loader))

print(images.shape)
print(labels)