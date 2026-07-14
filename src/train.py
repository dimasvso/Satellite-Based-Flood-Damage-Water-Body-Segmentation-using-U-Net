import os
import random
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Subset
from torch.amp import GradScaler, autocast
import segmentation_models_pytorch as smp
from src.dataset import WaterDataset
from src.model import build_unet
from tqdm import tqdm

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def train():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_transform = A.Compose([
        A.Resize(256, 256),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5, border_mode=0),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    val_transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    BASE_DIR = os.getcwd()
    IMAGE_DIR = os.path.join(BASE_DIR, "dataset", "images")
    MASK_DIR = os.path.join(BASE_DIR, "dataset", "masks")
    
    train_dataset = WaterDataset(image_dir=IMAGE_DIR, mask_dir=MASK_DIR, transform=train_transform)
    val_dataset = WaterDataset(image_dir=IMAGE_DIR, mask_dir=MASK_DIR, transform=val_transform)
    
    num_data = len(train_dataset)
    indices = list(range(num_data))
    split = int(np.floor(0.2 * num_data))
    
    np.random.shuffle(indices)
    train_idx, val_idx = indices[split:], indices[:split]
    
    train_sub = Subset(train_dataset, train_idx)
    val_sub = Subset(val_dataset, val_idx)
    
    train_loader = DataLoader(train_sub, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_sub, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    
    model = build_unet().to(device)
    
    criterion = smp.losses.DiceLoss(mode="binary")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
    scaler = GradScaler('cuda')
    
    epochs = 20
    best_iou = 0.0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for images, masks in train_bar:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            
            with autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, masks)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())
            
        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)
        
        model.eval()
        val_loss = 0.0
        
        tp_list, fp_list, fn_list, tn_list = [], [], [], []
        
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
        with torch.no_grad():
            for images, masks in val_bar:
                images = images.to(device)
                masks = masks.to(device)
                
                with autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, masks)
                    
                val_loss += loss.item()
                
                prob = torch.sigmoid(outputs)
                preds = (prob > 0.5).float()
                
                tp, fp, fn, tn = smp.metrics.get_stats(preds.long(), masks.long(), mode='binary', threshold=0.5)
                tp_list.append(tp)
                fp_list.append(fp)
                fn_list.append(fn)
                tn_list.append(tn)
        
        avg_val_loss = val_loss / len(val_loader)
        
        tp = torch.cat(tp_list)
        fp = torch.cat(fp_list)
        fn = torch.cat(fn_list)
        tn = torch.cat(tn_list)
        
        iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro")
        dice = smp.metrics.f1_score(tp, fp, fn, tn, reduction="micro")
        
        print(f"\n--- Epoch {epoch+1} Metrics ---")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss:   {avg_val_loss:.4f}")
        print(f"Val IoU:    {iou:.4f}")
        print(f"Val Dice:   {dice:.4f}")
        
        if iou > best_iou:
            best_iou = iou
            os.makedirs("weights", exist_ok=True)
            torch.save(model.state_dict(), "weights/best_model.pth")
            print(f"=> Saved New Best Model with IoU: {best_iou:.4f}")
        print("-" * 30)

if __name__ == "__main__":
    train()