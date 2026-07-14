import os
import glob
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.model import build_unet

def evaluate_single_image(image_path, mask_path=None, output_path="result.png"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = build_unet()
    model.load_state_dict(torch.load("weights/best_model.pth", map_location=device))
    model.to(device)
    model.eval()
    
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_height, original_width = image.shape[:2]
    
    transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    transformed = transform(image=image)
    input_tensor = transformed["image"].unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output)
        pred = (prob > 0.5).float().cpu().squeeze().numpy()
        
    pred_resized = cv2.resize(pred, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
    
    plt.figure(figsize=(12, 6))
    
    if mask_path and os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        plt.subplot(1, 3, 1)
        plt.title("Original Image")
        plt.imshow(image)
        plt.axis("off")
        
        plt.subplot(1, 3, 2)
        plt.title("Ground Truth Mask")
        plt.imshow(mask, cmap="gray")
        plt.axis("off")
        
        plt.subplot(1, 3, 3)
        plt.title("Predicted Mask")
        plt.imshow(pred_resized, cmap="gray")
        plt.axis("off")
    else:
        plt.subplot(1, 2, 1)
        plt.title("Original Image")
        plt.imshow(image)
        plt.axis("off")
        
        plt.subplot(1, 2, 2)
        plt.title("Predicted Mask")
        plt.imshow(pred_resized, cmap="gray")
        plt.axis("off")
        
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Hasil prediksi berhasil disimpan di: {output_path}")

if __name__ == "__main__":
    images = glob.glob("dataset/images/*")
    if len(images) > 0:
        test_img = images[0]
        filename = os.path.basename(test_img)
        name, ext = os.path.splitext(filename)
        
        test_mask = os.path.join("dataset", "masks", name + ".png")
        if not os.path.exists(test_mask):
            test_mask = os.path.join("dataset", "masks", name + ".jpg")
            
        evaluate_single_image(test_img, test_mask if os.path.exists(test_mask) else None)
    else:
        print("Tidak ada gambar di folder dataset/images untuk dievaluasi.")