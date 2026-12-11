# Klasifikasi Citra Biji Kopi Dengan Fitur Statistik RGB dan Algoritma SVM

Project ini adalah sistem pengolahan citra digital dan klasifikasi jenis biji kopi sangrai (**Arabika**, **Liberika**, dan **Robusta**) berbasis Machine Learning klasik tanpa Deep Learning. Metode diadaptasi dari jurnal *Klasifikasi Citra Biji Kopi Dengan Fitur Statistik RGB dan Algoritma SVM* (Faridah, Sari, & Maulana, 2026), dengan mengekstrak statistik warna langsung dari kanal Red, Green, dan Blue (RGB) lalu mengklasifikasikannya menggunakan **Support Vector Machine (SVM)** melalui tangkapan kamera maupun upload gambar.

## Cara Kerja Singkat

1. Gambar dari kamera atau upload di-resize ke ukuran standar `256x256` piksel.
2. Sistem mengecek keberadaan objek biji kopi pada frame sebagai panduan deteksi kamera, lalu mengekstrak fitur:
   - **9 fitur statistik RGB** dari seluruh citra tanpa konversi ruang warna:
     - **Kanal Red**: `R_mean`, `R_std`, `R_skew`
     - **Kanal Green**: `G_mean`, `G_std`, `G_skew`
     - **Kanal Blue**: `B_mean`, `B_std`, `B_skew`
   - **4 fitur bentuk** dari kontur biji terbesar, dihitung pada resolusi asli (hanya jika objek terdeteksi, selain itu bernilai 0):
     - `area_ratio`: luas biji dibagi luas gambar
     - `circularity`: `4π·luas / keliling²` (1 = lingkaran sempurna)
     - `aspect_ratio`: sisi panjang dibagi sisi pendek kotak pembungkus minimum
     - `solidity`: luas biji dibagi luas cembungnya
3. Fitur dinormalisasi dengan `StandardScaler` di dalam `Pipeline` dan diproses oleh model **SVM** (membandingkan 4 skenario pengujian: kernel **Linear** vs **RBF** pada split **80:20** dan **70:30**, dengan tuning parameter lewat **5-fold cross-validation** pada data latih). Setiap skenario dijalankan untuk dua set fitur: `warna` (9 fitur) dan `warna+bentuk` (13 fitur). Model terbaik dipilih dari CV F1-macro di antara 8 kombinasi tersebut, tanpa menyentuh data test.

## Dataset dan Hasil Evaluasi

Dataset di folder `archive/` berisi **1.913 gambar** biji kopi (`640x640` JPEG):

- **Arabika**: 633 gambar
- **Liberika**: 639 gambar
- **Robusta**: 641 gambar

Seluruh **1.913 gambar (100,0%)** terdeteksi keberadaan objeknya. Pemilihan skenario terbaik ditentukan dari skor **CV F1-Macro** pada data latih tanpa menyentuh data test.

### Perbandingan 8 Skenario (4 skenario × 2 set fitur)

Dataset: [adityaahfazh/dataset-klasifikasi-jenis-biji-kopi](https://www.kaggle.com/datasets/adityaahfazh/dataset-klasifikasi-jenis-biji-kopi) (Kaggle, lisensi MIT), 1.913 gambar. Model aktif dipilih dari CV F1-macro, tanpa menyentuh data test.

| Skenario | Fitur | Test Accuracy | F1-Macro | CV F1-Macro | Overfitting gap |
| --- | --- | --- | --- | --- | --- |
| S1 (80:20 Linear) | warna (9) | 69,71% | 69,64% | 67,77% | 0,0125 |
| **S2 (80:20 RBF)** | **warna (9)** | **97,91%** | **97,90%** | **97,91%** | **0,0137** (model aktif) |
| S3 (70:30 Linear) | warna (9) | 70,91% | 70,88% | 65,64% | 0,0165 |
| S4 (70:30 RBF) | warna (9) | 97,74% | 97,73% | 96,94% | 0,0216 |
| S1 (80:20 Linear) | warna+bentuk (13) | 73,11% | 73,08% | 73,93% | 0,0077 |
| S2 (80:20 RBF) | warna+bentuk (13) | 95,82% | 95,82% | 96,34% | 0,0333 |
| S3 (70:30 Linear) | warna+bentuk (13) | 74,74% | 74,66% | 72,77% | 0,0148 |
| S4 (70:30 RBF) | warna+bentuk (13) | 96,17% | 96,17% | 96,03% | 0,0367 |

Kesimpulan: fitur bentuk membantu kernel Linear (naik sekitar 3–4 poin), tetapi menurunkan kernel RBF sekitar 1–2 poin. Model aktif tetap `S2 (80:20 RBF) [warna]`. Hasil ini tidak mendukung hipotesis bahwa bentuk meningkatkan akurasi model aktif.

### Hasil sebelumnya (9 fitur warna, sebelum penambahan bentuk)

| Skenario | Split Data | Kernel | Test Accuracy | Precision | Recall | F1-Macro | AUC-ROC | CV F1-Macro | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 80:20 | Linear (`C=100.0`) | 69,71% | 69,70% | 69,71% | 69,64% | 81,02% | 67,77% | Pembanding |
| S2 | 80:20 | RBF (`C=100.0, gamma=0.5`) | 97,91% | 97,95% | 97,91% | 97,90% | 98,95% | 97,91% | Model Aktif |
| S3 | 70:30 | Linear (`C=100.0`) | 70,91% | 71,05% | 70,91% | 70,88% | 82,19% | 65,64% | Pembanding |
| S4 | 70:30 | RBF (`C=100.0, gamma=0.5`) | 97,74% | 97,74% | 97,74% | 97,73% | 99,12% | 96,94% | Pembanding |

*Catatan: Pada skenario aktif **S2 (80:20 RBF)** dengan 1.530 data train dan 383 data test, nilai `overfitting_gap` (`train_f1 - cv_f1`) tercatat sebesar `0,0137`.*

### Skor Per Kelas (Skenario Aktif S2 pada 383 Data Test)

| Kelas | Test Samples | Precision | Recall | F1-Score |
| --- | --- | --- | --- | --- |
| Arabika | 127 | 98,44% | 99,21% | 98,82% |
| Liberika | 128 | 96,24% | 100,00% | 98,08% |
| Robusta | 128 | 99,18% | 94,53% | 96,80% |

## Library dan Tech Stack

Project ini berjalan di **Python 3.12** (dikelola lewat `uv`) dan frontend vanilla tanpa framework JS.

**Runtime libraries (`pyproject.toml`):**
- `fastapi` (`>=0.115.0`) - Web framework untuk REST API dan static files.
- `uvicorn[standard]` (`>=0.32.0`) - ASGI server untuk menjalankan backend secara lokal.
- `python-multipart` (`>=0.0.12`) - Menangani upload file gambar (`multipart/form-data`, batas 10 MB).
- `opencv-python-headless` (`>=4.10.0.84`) - Resize gambar `256x256`, konversi BGR ke RGB, dan deteksi keberadaan objek.
- `scikit-learn` (`>=1.5.2`) - `StandardScaler`, `GridSearchCV`, `CalibratedClassifierCV`, algoritma **SVM** (Linear & RBF), serta metrik evaluasi.
- `numpy` (`>=1.26.4,<2.3.0`) - Perhitungan mean, standard deviation, dan skewness tiap kanal RGB.
- `joblib` (`>=1.4.2`) - Menyimpan dan memuat file model terlatih (`.joblib`).

**Dev dan testing libraries:**
- `pytest` (`>=8.3.3`) - Test runner untuk 19 automated test.
- `httpx` (`>=0.27.2`) - HTTP client untuk pengujian endpoint FastAPI.

**Frontend:**
- HTML5, CSS3, dan Vanilla JavaScript menggunakan WebRTC `navigator.mediaDevices.getUserMedia` untuk kamera live (tanpa library eksternal).

## Struktur Folder

- `ml/features.py` - Preprocessing `256x256`, deteksi keberadaan objek, ekstraksi 9 fitur statistik RGB, dan 4 fitur bentuk.
- `ml/histograms.py` - Ekstraksi histogram intensitas warna RGB (`0–255`) untuk 3 sampel per jenis kopi (representatif & acak) beserta generator aset awal.
- `ml/train.py` - Script training dan evaluasi 4 skenario SVM (`S1` hingga `S4`).
- `app/main.py` - Server FastAPI (`/`, `/api/health`, `/api/predict`, `/api/sample-histograms`, `/api/dataset-image/{rel_path}`).
- `app/static/` - Antarmuka kamera, upload gambar, 3 grafik garis histogram RGB (3×3 sampel), panel hasil prediksi, dan ringkasan fitur.
- `archive/` - Dataset gambar per kelas (`arabika`, `liberika`, `robusta`).
- `artifacts/` - Model terlatih (`coffee_model.joblib`) dan metrik (`metrics.json`), ikut di repo.
- `tests/` - Automated test untuk fitur, training, API, dan frontend.

## Cara Menjalankan Project

Pastikan `uv` sudah terpasang di mesin Anda, lalu masuk ke folder project:

```bash
cd <folder-project-ini>
```

### 1. Install Dependencies

```bash
uv sync --dev
```

### 2. Training Model (Opsional)

Folder `archive/` (dataset) tidak ikut di repo karena ada di `.gitignore`. Model terlatih sudah ikut di `artifacts/`, jadi aplikasi langsung jalan tanpa training. Untuk melatih ulang, letakkan dataset di `archive/` lalu jalankan:

```bash
uv run python -m ml.train --data-dir archive --output-dir artifacts
```

Hasil training menimpa `artifacts/coffee_model.joblib` dan `artifacts/metrics.json`.

### 3. Jalankan Aplikasi

```bash
uv run uvicorn app.main:app --reload
```

Buka browser dan akses:

```text
http://127.0.0.1:8000
```

Tips kamera: letakkan 1 biji kopi di tengah guide box di atas kertas putih atau background polos terang agar objek terdeteksi jelas. Jika tidak ada kamera atau izin ditolak, gunakan tombol **Upload Gambar**.

### 4. Jalankan Test

```bash
uv run pytest -v
```
