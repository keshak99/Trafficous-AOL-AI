# Trafficous — Dokumentasi Teknis

Sistem analisis risiko lalu lintas berbasis citra satelit: deteksi persimpangan dengan CNN (MobileNetV2) dan pengelompokan risiko dengan K-Means.

---

## 1. Algoritma saat ini (cara berjalan)

### A. Pipeline aplikasi web

```
Upload Citra → CNN Scan → Review Titik → Bangun Graf → K-Means Risiko → Laporan
```

1. **Upload** screenshot satelit + isi skala (meter/piksel). Gambar disimpan di `uploads/`, sesi disimpan di memori server.
2. **Scan CNN**: deteksi persimpangan otomatis (detail di bagian B).
3. **Review**: pengguna menambah / mengedit / menghapus titik persimpangan.
4. **Bangun graf**: tiap persimpangan = node, tiap segmen jalan = edge. Tiap edge diisi jumlah lajur dan demand (kendaraan/jam).
5. **K-Means**: clustering edge berdasarkan load ratio → level risiko.
6. **Laporan**: ringkasan jaringan, distribusi risiko, segmen berisiko tinggi, rekomendasi.

### B. Scan CNN (sliding window)

- Jendela tile **128×128 piksel**, digeser dengan langkah **64 piksel** (`STRIDE_FRAC = 0.5`, tumpang tindih 50%).
- Setiap tile diklasifikasi → `3-way` / `4-way` / `no-intersection`.
- Tile dipertahankan jika kelasnya bukan `no-intersection` **dan** keyakinan ≥ **0.55** (`CONF_THRESH`).
- Hit yang berdekatan (< **80 piksel**, `MERGE_DIST`) digabung per cluster; posisi titik = **centroid** cluster, label = anggota dengan keyakinan tertinggi.

### C. Graf & kapasitas

- Kapasitas edge = jumlah lajur × **1.800 kendaraan/jam** (standar sederhana HCM).
- Load ratio = demand ÷ kapasitas.
- Panjang edge = jarak piksel antar node × skala (meter/piksel).

### D. K-Means risiko

- Fitur: load ratio tiap edge.
- Jumlah cluster: 3 (low / medium / high), diurutkan dari pusat cluster terendah ke tertinggi.
- Output: level risiko per edge + statistik per cluster (jumlah, rata-rata, maksimum).

### E. Pelatihan model

- Split dataset **per screenshot** (bukan per tile) → `tiles/train` dan `tiles/val` (80/20 per kelas).
- Tiap screenshot dipotong menjadi tile (stride 32).
- Pelabelan per tile: tile yang pusatnya ≤ `POS_RADIUS` (48 px) dari titik persimpangan diberi label kelasnya; sisanya `no-intersection`. Titik persimpangan diasumsikan di tengah gambar, kecuali diisi lewat `INTERSECTION_POINTS`.
- Transfer learning 2 fase:
  - **Fase 1**: MobileNetV2 dibekukan, hanya head (GAP → Dropout → Dense) dilatih.
  - **Fase 2**: 50 layer terakhir MobileNetV2 dibuka (fine-tune), learning rate 1e-5.
- EarlyStopping (patience 3) di kedua fase.

---

## 2. Input, komposisi, dan output AI

### Input

| Properti | Nilai |
|---|---|
| Bentuk | `(128, 128, 3)` — tinggi, lebar, kanal RGB |
| Nilai piksel | `[0, 255]` (float32) |
| Normalisasi | `Rescaling(1/127.5, offset=-1)` di dalam model → rentang `[-1, 1]` |
| Augmentasi (hanya training) | Rotasi, translasi 10%, flip horizontal, zoom 15% |

### Komposisi model

```
Input (128×128×3)
  → Rescaling(1/127.5, offset=-1)
  → Augmentasi (hanya saat training)
  → MobileNetV2 (include_top=False, bobot ImageNet)   [dibekukan di fase 1]
  → GlobalAveragePooling2D
  → Dropout(0.2)
  → Dense(3, softmax)
```

- Total parameter ± **2,26 juta**; head yang dilatih di fase 1: **3.843**.
- Urutan kelas (alfabetis): `['3-way', '4-way', 'no-intersection']` — **harus sama** dengan `CLASS_NAMES` di aplikasi.

### Output

- Vektor probabilitas 3 kelas (softmax), contoh `[0.02, 0.88, 0.10]`.
- Aplikasi mengambil kelas dengan probabilitas tertinggi; jika bukan `no-intersection` dan ≥ 0.55 → dianggap persimpangan.

### Konfigurasi inferensi aplikasi (`backend/model_utils.py`)

| Parameter | Nilai |
|---|---|
| `TILE_SIZE` | 128 |
| `STRIDE_FRAC` | 0.5 (stride 64 px) |
| `CONF_THRESH` | 0.55 |
| `MERGE_DIST` | 80 px |

---

## 3. Hasil uji awal

### Model legacy milik teman

- Scan satu citra uji: **16 titik**, semuanya `3-way` dengan keyakinan ± **0,89** → klasifier jenuh.
- Model lama tidak bisa dimuat langsung di Keras 3 (`Unknown layer: 'TrueDivide'`); dikonversi ulang dengan prediksi identik (selisih maksimum 0,0).

### Dataset uji (10–20 screenshot per kelas)

```
train -> {'3-way': 118, '4-way': 86, 'no-intersection': 1947}  | total 2151
val   -> {'3-way':  28, '4-way': 24, 'no-intersection':  489}  | total 541
```

### Evaluasi di validation set

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 3-way | 0,04 | 0,14 | 0,06 | 28 |
| 4-way | 0,15 | 0,62 | 0,24 | 24 |
| no-intersection | 0,94 | 0,66 | 0,77 | 489 |
| **Akurasi** | | | **0,63** | 541 |
| **Macro avg** | 0,38 | 0,47 | 0,36 | 541 |

**Interpretasi:**

- Model sudah mulai mendeteksi persimpangan (recall 4-way 0,62), tapi **precision rendah** → banyak positif palsu.
- `no-intersection` mendominasi (± 90% tile) → perlu class weights (sudah ditambahkan di notebook).
- Val positives sangat sedikit (28 + 24) → metrik masih sangat fluktuatif.
- Akurasi 1,00 sebelumnya adalah **ilusi** (validation hanya berisi `no-intersection`); angka 0,63 adalah hasil yang nyata.

### Uji aplikasi dengan model baru (128×128)

- Citra uji kecil (map view, 273×213): **1 titik** → `4-way`, keyakinan 0,594.
- Jauh lebih selektif dibanding model legacy (16 titik).

---

## 4. Variabel yang dapat diubah

### A. Pemotongan tile (`# ── 3. Potong Tiles`)

| Parameter | Default | Jika dinaikkan ↑ | Jika diturunkan ↓ |
|---|---|---|---|
| `POS_RADIUS` | 48 px | Lebih banyak positif (recall naik), batas positif lebih longgar | Lebih sedikit & lebih ketat; risiko kehilangan pola |
| `VAL_FRAC` | 0,2 | Metrik lebih stabil, data training berkurang | Data training lebih banyak, metrik berisik |
| `STRIDE` | 32 | 64: tile lebih sedikit, cepat, tumpang tindih rendah | 16: 4× tile, lebih rapat, lebih lambat |
| `TILE_SIZE` | 64 (notebook) / 128 (model saat ini) | Konteks lebih luas, **harus sama** dengan aplikasi | Konteks kurang |
| `SEED` | 42 | Split berbeda | Cek stabilitas hasil |
| `INTERSECTION_POINTS` | {} | Koordinat persis per file → label lebih akurat | Asumsi pusat gambar |

### B. Dataset & model (`# ── 4. Datasets & Model`)

| Parameter | Default | Jika dinaikkan ↑ | Jika diturunkan ↓ |
|---|---|---|---|
| `BATCH` | 32 | Gradien stabil, RAM lebih besar | Lebih berisik |
| `RandomRotation` | 0,05 | Invarian rotasi lebih kuat, bisa tak realistis | Augmentasi lemah, risiko overfit |
| `RandomTranslation` | 0,1 | Invarian posisi | Kurang |
| `RandomZoom` | 0,15 | Lebih tahan beda zoom | Kurang |
| `Dropout` | 0,2 | Regularisasi lebih kuat (data kecil) | Kurang, jika underfit |
| `class_weight` | balanced | Recall naik, precision turun | Cenderung menebak kelas mayoritas |
| Unfreeze fase 2 | 50 layer | Kapasitas naik, risiko overfit | Lebih aman |
| `EPOCHS` / `patience` | 10 / 3 | Latihan lebih lama | Berhenti lebih cepat |

### C. Evaluasi (`# ── 7. Evaluasi`)

| Parameter | Efek |
|---|---|
| Ambang keyakinan (0,5 → 0,9) | Ambang naik → precision naik, recall turun |

### D. Inferensi aplikasi (`backend/model_utils.py`)

| Parameter | Default | Jika dinaikkan ↑ | Jika diturunkan ↓ |
|---|---|---|---|
| `CONF_THRESH` | 0,55 | Lebih sedikit titik, lebih pasti | Lebih banyak titik, termasuk noise |
| `MERGE_DIST` | 80 px | Titik digabung lebih agresif | Lebih banyak titik terpisah |
| `STRIDE_FRAC` | 0,5 | 1,0: jendela sedikit, cepat, bisa terlewat | 0,25: rapat, lambat, cakupan lebih baik |

---

## 5. Yang perlu dilakukan untuk akurasi lebih baik

1. **Tambah data** — terutama `4-way` yang paling sedikit. Target 100 screenshot per kelas.
2. **Konsistenkan zoom dan sumber citra** (satelit vs map view jangan dicampur sembarangan).
3. **Anotasi koordinat persimpangan** (`INTERSECTION_POINTS`) bila screenshot tidak berpusat di persimpangan.
4. **Bersihkan dataset**: buang gambar < ukuran tile (contoh: `4way_12.png` menghasilkan 0 tile).
5. **Seimbangkan kelas** dengan class weights (atau subsampling negatif) dan evaluasi per kelas (recall/F1), bukan akurasi.
6. **Sweep ambang keyakinan** di validation set untuk memilih operating point.
7. **Uji beberapa seed** untuk memastikan hasil tidak kebetulan split.
8. Pertimbangkan **hard-negative mining** (tile latar yang sering salah) untuk menekan positif palsu.

---

## Lampiran: Catatan teknis

- **Keras 3**: `ImageDataGenerator` sudah tidak ada → gunakan `keras.utils.image_dataset_from_directory`.
- **Format `.h5`**: model lama Keras 2 dengan layer `TrueDivide` tidak bisa dimuat di Keras 3 → konversi (versi asli disimpan di `model/cnn_model_legacy.h5.bak`).
- **Preprocessing harus konsisten** antara training dan aplikasi: model saat ini mengharapkan `[0, 255]`; jangan membagi piksel dengan 255 di sisi aplikasi.
- **Lingkungan lokal**: Python 3.14, TensorFlow 2.22, venv proyek di drive D.
