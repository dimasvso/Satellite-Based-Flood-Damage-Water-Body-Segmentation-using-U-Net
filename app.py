import streamlit as st
import torch
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.model import build_unet
from PIL import Image

st.set_page_config(layout="wide")
st.title("Satellite Image Water Segmentation")
st.write("Unggah gambar satelit untuk mendeteksi area air secara real-time.")

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet()
    model.load_state_dict(torch.load("weights/best_model.pth", map_location=device))
    model.to(device)
    model.eval()
    return model, device

model, device = load_model()

uploaded_file = st.file_uploader("Pilih gambar satelit...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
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
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Gambar Asli")
        st.image(image, use_container_width=True)
        
    with col2:
        st.subheader("Prediksi Area Air")
        mask_rgb = np.zeros_like(image)
        mask_rgb[pred_resized == 1] = [0, 120, 255]
        
        overlay = cv2.addWeighted(image, 0.7, mask_rgb, 0.3, 0)
        st.image(overlay, use_container_width=True)