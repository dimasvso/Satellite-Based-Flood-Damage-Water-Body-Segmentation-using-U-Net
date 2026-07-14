# Satellite Image Water Segmentation using U-Net

Sistem segmentasi semantik berbasis Deep Learning yang dirancang khusus untuk mendeteksi dan memetakan area permukaan air (sungai, danau, waduk) pada citra satelit secara akurat dan efisien. Proyek ini dibangun menggunakan arsitektur U-Net dengan encoder ResNet34 yang telah dioptimasi untuk berjalan pada perangkat kartu grafis konsumen (GPU VRAM terbatas) menggunakan Mixed Precision Training.

## Fitur Utama

* **Arsitektur Production-Grade:** Menggunakan kombinasi U-Net dan pretrained ResNet34 sebagai backbone untuk ekstraksi fitur spasial yang superior.
* **Mixed Precision Training (AMP):** Implementasi `torch.amp` untuk komputasi FP16, memangkas penggunaan VRAM hingga 50% dan mempercepat waktu training pada GPU CUDA.
* **Robust Data Augmentation:** Pipeline augmentasi berbasis Albumentations yang disesuaikan untuk karakteristik citra satelit (seperti rotasi 90 derajat bebas arah dan flip vertikal/horizontal) guna mencegah overfitting.
* **Smooth Convergence:** Memanfaatkan `AdamW` optimizer dengan `CosineAnnealingLR` scheduler untuk penurunan learning rate yang stabil hingga mencapai titik global minimum.
* **Interactive Web App Prototype:** Dilengkapi dengan aplikasi web lokal interaktif berbasis Streamlit untuk pengujian inferensi model secara real-time melalui mekanisme drag-and-drop.

## Performa Model (Epoch 20)

Evaluasi model dilakukan secara ketat menggunakan split dataset validasi yang bersih dari kebocoran data (*data leakage*). Berikut hasil akhir metrik evaluasi:

| Metrik Evaluasi | Skor Akhir | Status |
| :--- | :--- | :--- |
| **Train Loss (Dice)** | 0.1604 | Konvergen |
| **Val Loss (Dice)** | 0.1654 | Optimal (No Overfitting) |
| **Val IoU (Jaccard Index)** | **72.72%** | Sangat Baik |
| **Val Dice Score (F1-Score)** | **84.20%** | Sangat Presisi |

## Struktur Proyek

```text
satellite-unet-segmentation/
├── app.py
├── result.png
├── requirements.txt
├── weights/
│   └── best_model.pth
├── dataset/
│   ├── images/
│   └── masks/
└── src/
    ├── dataset.py
    ├── model.py
    ├── train.py
    └── evaluate.py
```

##  Instalasi & Penggunaan

### 1. Kloning Repositori & Persiapan Environment
```bash
git clone https://github.com/username/satellite-unet-segmentation.git
cd satellite-unet-segmentation
python -m venv venv
```

Aktifkan virtual environment sesuai OS Anda, kemudian instal dependensi dengan dukungan CUDA:
```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 2. Proses Training Model
Untuk melatih kembali model menggunakan konfigurasi advanced parameter yang sudah diatur:
```bash
python -m src.train
```

### 3. Evaluasi Statis
Untuk melakukan pengujian visual pada satu sampel gambar dari dataset dan menghasilkan output perbandingan:
```bash
python -m src.evaluate
```

### 4. Menjalankan Prototype Web Aplikasi
Untuk meluncurkan dashboard aplikasi interaktif berbasis web:
```bash
streamlit run app.py
```

## Visualisasi Hasil

Berikut adalah perbandingan performa segmentasi piksel air antara citra asli, masker target (ground truth), dan hasil prediksi model U-Net yang disimpan pada `result.png`:

![Predict Result](result.png)