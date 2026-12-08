# Smart Parking Alignment & Monitoring — ML Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Opy-ka/ml-japil/blob/main/smart_parking_colab.ipynb)

Modul Machine Learning untuk **Smart Parking Alignment & Monitoring System** (klasifikasi kondisi parkir sepeda motor berbasis gambar menggunakan **MobileNetV2 Transfer Learning**).

> **Langsung coba tanpa install apa-apa:** Klik tombol **Open in Colab** di atas (atau buka [smart_parking_colab.ipynb](https://colab.research.google.com/github/Opy-ka/ml-japil/blob/main/smart_parking_colab.ipynb)) untuk melihat evaluasi model, menguji prediksi dengan upload gambar, atau melatih ulang model di Google Colab.

## Kategori Klasifikasi

| Kelas (`class_name`) | Label Tampilan | Status Peringatan (`is_alert`) |
|---|---|---|
| `parkir_sesuai` | Parkir Sesuai | `false` (`NORMAL`) |
| `parkir_tidak_sejajar` | Parkir Tidak Sejajar | `true` (`PERINGATAN`) |
| `menghalangi_jalur` | Menghalangi Jalur | `true` (`PERINGATAN`) |

## Struktur File

```text
.
├── ml/
│   ├── config.py            # Konfigurasi path, label kelas, ukuran gambar, hyperparameter
│   ├── prepare_dataset.py   # Perbaikan orientasi EXIF, center-crop 224x224, stratified split 70/15/15
│   ├── train.py             # Training MobileNetV2 (feature extraction + fine-tuning + class weights)
│   ├── evaluate.py          # Evaluasi held-out test set & pembuatan confusion matrix
│   └── predict.py           # Modul inferensi (file lokal, PIL Image, dan ESP32-CAM /capture)
├── artifacts/
│   ├── parking_classifier.keras  # Model terlatih siap pakai
│   ├── class_names.json          # Metadata kelas & ukuran input
│   ├── dataset_report.json       # Statistik & peringatan dataset
│   ├── evaluation_metrics.json   # Metrik evaluasi test set
│   ├── confusion_matrix.png      # Visualisasi confusion matrix
│   └── training_curves.png       # Grafik accuracy & loss selama training
├── run_ml_pipeline.py       # Runner end-to-end (prepare -> train -> evaluate)
└── requirements.txt         # Dependensi Python
```

## Instalasi

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Cara Pakai Model (Langsung untuk Dashboard / Integrasi)

Model sudah terlatih di `artifacts/parking_classifier.keras`, sehingga bisa langsung digunakan tanpa training ulang.

### 1. Dari Python / Dashboard Streamlit

```python
from ml.predict import ParkingClassifier

clf = ParkingClassifier()

# Prediksi dari file lokal
result = clf.predict_file("path/ke/gambar.jpg")

# Atau langsung ambil gambar dari ESP32-CAM (/capture)
image, result = clf.predict_from_esp32("http://192.168.1.50/capture")

print(result)
# Contoh output:
# {
#   "class_name": "parkir_tidak_sejajar",
#   "display_label": "Parkir Tidak Sejajar",
#   "confidence": 0.991,
#   "is_alert": true,
#   "status": "PERINGATAN",
#   "probabilities": { ... }
# }
```

### 2. Dari CLI

```powershell
# Prediksi 1 gambar lokal
python -m ml.predict --image "path\ke\gambar.jpg"

# Prediksi langsung dari ESP32-CAM
python -m ml.predict --esp32-url "http://192.168.1.50/capture"
```

## Cara Training Ulang (Jika Menambah Foto Baru)

1. Letakkan folder dataset di `samsung japil/Dataset/` dengan 3 subfolder:
   - `parkir_sesuai/`
   - `parkir_tidak_sejajar/`
   - `menghalangi_jalur/`
2. Jalankan pipeline end-to-end:

```powershell
python run_ml_pipeline.py
```

> **Catatan:** Jika nanti saat pengujian *live* dengan ESP32-CAM akurasi terasa turun akibat perbedaan pencahayaan/resolusi kamera, tambahkan foto langsung dari ESP32-CAM ke ketiga subfolder dataset lalu jalankan `python run_ml_pipeline.py`.

## Ringkasan Evaluasi (Held-Out Test Set)

- **Total Dataset:** 278 gambar (Train: 194, Val: 42, Test: 42)
- **Test Accuracy:** 100.00% (42/42 tepat pada test set)
- Detail lengkap tersedia di `artifacts/evaluation_metrics.json`, `artifacts/confusion_matrix.png`, dan `artifacts/training_curves.png`.
