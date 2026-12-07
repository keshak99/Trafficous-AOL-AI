# Trafficous
### Sistem Analisis Risiko Lalu Lintas Berbasis Citra Satelit

**Mata Kuliah:** COMP6468031 Artificial Intelligence — BINUS Bandung  
**Judul:** *Sistem Pendukung Analisis Lalu Lintas Berbasis Citra Satelit: Deteksi Persimpangan dengan CNN dan Pengelompokan Risiko dengan K-Means*

---

## Alur Kerja

```
Upload Citra → CNN Scan → Review Titik → Bangun Graf → K-Means Risiko → Laporan
```

| Langkah | Deskripsi | AI yang digunakan |
|---------|-----------|-------------------|
| 1 | Upload screenshot satelit & masukkan skala | — |
| 2 | Sliding window + CNN klasifikasi tiles | **MobileNetV2 (supervised)** |
| 3 | User tinjau & edit titik persimpangan | — |
| 4 | Bangun graf node-edge, isi parameter (lajur, demand) | — |
| 5 | K-Means clustering load ratio → risk level | **K-Means (unsupervised)** |

---

## Struktur Proyek

```
trafficous/
├── backend/
│   ├── app.py            ← Flask API
│   ├── model_utils.py    ← CNN (MobileNetV2) + sliding window
│   └── graph_utils.py    ← Graf, kapasitas HCM, K-Means
├── frontend/
│   ├── templates/
│   │   └── index.html    ← UI 5-step
│   └── static/
│       ├── css/style.css
│       └── js/app.js
├── model/
│   └── cnn_model.h5      ← (isi setelah training)
├── uploads/              ← gambar yang diupload user
├── prepare_tiles.py      ← potong tiles dari screenshot
├── train_model.py        ← training lokal
├── trafficous_colab.ipynb← training di Google Colab
├── run.py                ← jalankan server
└── requirements.txt
```

---

## Instalasi & Menjalankan

```bash
# 1. Buat virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Jalankan server
python run.py

# 4. Buka browser
#    http://localhost:5000
```

---

## Training Model

### Opsi A — Google Colab (disarankan)
1. Buka `trafficous_colab.ipynb` di Google Colab
2. Upload dataset ke Google Drive dengan struktur:
   ```
   Drive/trafficous/screenshots/
     3-way/
     4-way/
     no-intersection/
   ```
3. Jalankan semua cell → model tersimpan di Drive
4. Download `cnn_model.h5` → letakkan di `trafficous/model/`

### Opsi B — Training Lokal
```bash
# Siapkan tiles dulu
python prepare_tiles.py --src_dir screenshots --out_dir data --tile 64 --stride 32

# Training
python train_model.py --data_dir data --epochs 20
```

### Demo tanpa model terlatih
Aplikasi tetap berjalan dalam **demo mode** — model MobileNetV2 dengan
bobot ImageNet digunakan tanpa fine-tuning. Deteksinya tidak akurat,
tapi semua fitur lain (graf, K-Means, laporan) tetap berfungsi penuh.

---

## Komponen AI

### Model 1 — CNN (Supervised Learning)
- Arsitektur: MobileNetV2 + head klasifikasi
- Input: tile 64×64 px
- Output: `3-way` / `4-way` / `no-intersection`
- Metode: transfer learning + data augmentation

### Model 2 — K-Means (Unsupervised Learning)
- Input: load ratio tiap edge = demand / kapasitas
- Kapasitas = jumlah lajur × 1800 veh/jam (HCM)
- Output: 3 klaster risiko (low / medium / high)
- Implementasi: `sklearn.cluster.KMeans`

---

## Penulis
Kelompok AOL AI — BINUS Bandung Semester 3
