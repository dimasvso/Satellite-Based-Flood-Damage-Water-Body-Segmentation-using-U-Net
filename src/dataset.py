import os
import cv2
import numpy as np
from torch.utils.data import Dataset

class WaterDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_name = self.images[index]
        img_path = os.path.join(self.image_dir, img_name)
        
        mask_name = img_name.replace('.jpg', '.png')
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        if not os.path.exists(mask_path):
            mask_path = os.path.join(self.mask_dir, img_name)

        image = np.array(cv2.imread(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = np.array(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE), dtype=np.float32)
        mask[mask > 0] = 1.0

        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]
            
        mask = np.expand_dims(mask, axis=0)

        return image, mask