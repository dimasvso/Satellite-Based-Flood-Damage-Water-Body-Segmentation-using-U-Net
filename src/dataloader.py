import os
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
from src.dataset import WaterDataset

BASE_DIR = os.getcwd()
IMAGE_DIR = os.path.join(BASE_DIR, "dataset", "images")
MASK_DIR = os.path.join(BASE_DIR, "dataset", "masks")

print(f"Mencari path: {IMAGE_DIR}")
print(f"Apakah folder images ada? {os.path.exists(IMAGE_DIR)}")

transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

dataset = WaterDataset(
    image_dir=IMAGE_DIR, 
    mask_dir=MASK_DIR, 
    transform=transform
)

dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

images, masks = next(iter(dataloader))
print(images.shape)
print(masks.shape)