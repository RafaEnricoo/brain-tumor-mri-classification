# Klasifikasi Tumor Otak pada Citra MRI

Klasifikasi empat kelas citra MRI otak (glioma, meningioma, pituitary, dan tanpa tumor) menggunakan *transfer learning*
ConvNeXt, dengan audit kebocoran data dan analisis *shortcut learning* pada dataset gabungan.

Proyek akhir mata kuliah **Pembelajaran Mesin**, Politeknik Negeri Semarang.

### Penyusun: Kelompok 5

| Nama | NIM |
|---|---|
| Muhammad Hikmal Alfaridzy B. | 4.33.24.2.13 |
| Rajaba Hamim Maududi | 4.33.24.2.18 |
| Muhammad Rafa Enrico | 4.33.24.2.15 |
| Muhammad Ibrahim | 4.33.24.2.14 |

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-1.0.11-FFD21E)
![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)

| Notebook | Isi | Buka |
|---|---|---|
| `01_data_preprocessing.ipynb` | Tahap 1 sampai 5: pemahaman data, EDA, preprocessing, pelabelan | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RafaEnricoo/brain-tumor-mri-classification/blob/main/01_data_preprocessing.ipynb) |
| `02_klasifikasi.ipynb` | Tahap 6 sampai 15: split, augmentasi, pemodelan, evaluasi, Grad-CAM | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RafaEnricoo/brain-tumor-mri-classification/blob/main/02_klasifikasi.ipynb) |

---

## Daftar isi
- [Hasil utama](#hasil-utama)
- [Dataset](#dataset)
- [Alur penelitian](#alur-penelitian)
- [Temuan penting](#temuan-penting)
- [Preprocessing](#preprocessing)
- [Pemodelan dan training](#pemodelan-dan-training)
- [Evaluasi](#evaluasi)
- [Riwayat percobaan](#riwayat-percobaan)
- [Perbandingan dengan penelitian terdahulu](#perbandingan-dengan-penelitian-terdahulu)
- [Cara menjalankan](#cara-menjalankan)
- [Struktur repositori](#struktur-repositori)
- [Keterbatasan](#keterbatasan)
- [Referensi](#referensi)

---

## Hasil utama

Model final **ConvNeXt-Tiny** (pretrained ImageNet-22k, resolusi 384×384) pada 1.376 citra uji:

| Accuracy | Precision | Recall | F1-score | Cohen's kappa | AUC |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **98,98%** | 98,99% | 98,99% | 98,98% | 0,9864 | 99,83% |

- 14 kesalahan dari 1.376 citra uji.
- Precision kelas *no tumor* 100%: tidak ada citra bertumor yang diprediksi sebagai tidak bertumor.
- Setara dengan tiga penelitian terbaru pada dataset yang sama (98,70% sampai 98,97%), dengan protokol yang
  menghapus seluruh citra duplikat dan citra yang bocor antara data latih dan data uji.

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Masoud Nickparvar, Kaggle),
versi 2, gabungan dari dataset Figshare, SARTAJ, dan Br35H.

| Kelas | Training | Testing | Total |
|---|---:|---:|---:|
| Glioma | 1.400 | 400 | 1.800 |
| Meningioma | 1.400 | 400 | 1.800 |
| No tumor | 1.400 | 400 | 1.800 |
| Pituitary | 1.400 | 400 | 1.800 |
| **Total** | **5.600** | **1.600** | **7.200** |

Dataset tidak disertakan di repositori ini. Notebook mengunduhnya otomatis melalui `kagglehub`.

## Alur penelitian

```
Notebook 1                                  Notebook 2
──────────                                  ──────────
1. Import library                           6.  Split data (stratified 80:20)
2. Data understanding                       7.  Augmentasi data
3. Exploratory data analysis                8.  Pemodelan (transfer learning)
4. Preprocessing                            9.  Training dan validasi
5. Pelabelan dan penyimpanan  ──── .npz ──► 10. Evaluasi
                                            11. Analisis efisiensi
                                            12. Perbandingan dengan penelitian terdahulu
                                            13. Interpretasi model (Grad-CAM)
                                            14. Validasi silang 5-fold (opsional)
                                            15. Kesimpulan
```

Hasil Notebook 1 disimpan ke Google Drive sehingga Notebook 2 dapat dijalankan berulang tanpa mengulang preprocessing.

## Temuan penting

### 1. Kebocoran data pada pembagian bawaan
Audit hash MD5 menemukan **115 citra latih yang identik dengan citra uji**, 190 duplikat di dalam data latih, dan
21 duplikat di dalam data uji. Seluruhnya dihapus dari data latih sebelum training.

### 2. *Shortcut learning* akibat perbedaan sumber citra
Karakteristik teknis kelas *no tumor* sangat berbeda dari kelas tumor:

| Karakteristik | Kelas tumor | No tumor |
|---|---|---|
| Resolusi median | 512×512 | 228×243 |
| Citra berukuran 512×512 | 86% sampai 96% | 1,1% |
| Citra grayscale | 39% sampai 78% | 1,6% |

Pada pembagian bawaan, seluruh glioma latih berukuran 512×512, sedangkan 76 glioma uji berasal dari sumber lain.
Model mencapai **akurasi validasi 99,62% tetapi akurasi uji hanya 95,06%**, karena gaya citra dipelajari sebagai
petunjuk kelas. Masalah ini diatasi dengan pembagian ulang stratified dan augmentasi kualitas citra.

## Preprocessing

![Tahapan preprocessing](assets/preprocessing.png)

| Langkah | Proses | Alasan |
|---|---|---|
| Deduplikasi | Hash MD5 citra grayscale 64×64 | Menghapus kebocoran dan duplikasi |
| Grayscale | Konversi ke 1 channel | Jumlah channel campuran (1, 3, dan 4) |
| Crop area otak | Threshold, morfologi, kontur terbesar | Background rata-rata 46,4% area citra |
| CLAHE | `clipLimit=2.0`, petak 8×8 | Kontras antarcitra bervariasi |
| Resize | 384×384, `INTER_AREA` | Terdapat 242 variasi lebar dan 266 variasi tinggi |

Setelah preprocessing, porsi background turun dari 46,4% menjadi 20,8%, dan data latih tersisa 5.299 citra.

## Pemodelan dan training

| Komponen | Konfigurasi |
|---|---|
| Model | ConvNeXt-Tiny, EfficientNetV2-S, ConvNeXt-Small (384), pretrained ImageNet-21k/22k |
| Fine-tuning | Seluruh lapisan, head diganti menjadi 4 kelas |
| Optimizer | AdamW, learning rate 2×10⁻⁴, weight decay 0,05 |
| Jadwal learning rate | Warmup 2 epoch, cosine decay |
| Regularisasi | Label smoothing 0,1, MixUp/CutMix, drop path 0,2, gradient clipping |
| EMA bobot | decay 0,999 |
| Augmentasi | Random resized crop, flip, affine, brightness/contrast, downscale/kompresi JPEG/blur, noise, coarse dropout |
| Training | 25 epoch, batch 24, mixed precision FP16, GPU Tesla T4 |

Pembagian data: data latih bersih dan data uji unik digabung (6.878 citra), lalu dibagi stratified menjadi
80% latih (90% latih dan 10% validasi) dan 20% uji (1.376 citra).

## Evaluasi

| Kurva training | Confusion matrix |
|---|---|
| ![Kurva training](assets/kurva_training.png) | ![Confusion matrix](assets/confusion_matrix.png) |

| Kelas | Precision | Recall | F1-score | Jumlah |
|---|---:|---:|---:|---:|
| Glioma | 99,15% | 98,31% | 98,73% | 356 |
| Meningioma | 97,38% | 99,41% | 98,38% | 337 |
| No tumor | 100,00% | 98,79% | 99,39% | 331 |
| Pituitary | 99,43% | 99,43% | 99,43% | 352 |

Kesalahan terbanyak adalah glioma yang diprediksi meningioma (6 citra). Citra yang sama salah diklasifikasikan oleh
seluruh model pada seluruh percobaan, dan sebagian di antaranya memiliki label yang meragukan.

### Interpretasi dengan Grad-CAM

![Grad-CAM](assets/gradcam.png)

Untuk meningioma dan pituitary, aktivasi terfokus pada massa tumor. Untuk *no tumor*, aktivasi tersebar pada jaringan
korteks. Pada contoh glioma, aktivasi berada pada struktur terang di sisi lateral kepala, bukan pada area tumor,
sehingga dicatat sebagai keterbatasan.

### Efisiensi

| Model | Parameter | GFLOPs (384×384) | Inferensi (T4) | Akurasi uji |
|---|---:|---:|---:|---:|
| **ConvNeXt-Tiny** | 27,8 juta | 13,1 | ±13 ms/citra | **98,98%** |
| EfficientNetV2-S | 20,2 juta | 8,4 | ±19 ms/citra | 98,84% |
| ConvNeXt-Small | 49,5 juta | 25,5 | ±24 ms/citra | 98,69% |

## Riwayat percobaan

| # | Konfigurasi | Akurasi uji |
|---|---|---:|
| P1 | Pembagian bawaan, 256×256 | 95,06% |
| P2 | Pembagian ulang 80:20, 256×256 | 98,84% |
| P3 | Pembagian ulang 80:20, 384×384 | **98,98%** |
| P4 | P3 + ConvNeXt-Small dan ensemble | 98,69% sampai 98,76% |
| P5 | ConvNeXt-Tiny dilatih dengan data latih + validasi | 98,55% (98,69% dengan TTA) |

Notebook hasil tiap percobaan tersimpan di folder [`arsip_percobaan/`](arsip_percobaan/). Hasil P5 terdapat di
`02_klasifikasi.ipynb`.

## Perbandingan dengan penelitian terdahulu

![Perbandingan](assets/perbandingan.png)

| Penelitian | Metode | Data | Akurasi |
|---|---|---|---:|
| Akhbari & Nazmdeh (2027) | InceptionResNetV2 fine-tuned | 7.023 citra, 5-fold CV | 98,70% |
| Prayogo, Karimah, & Nambo (2026) | HayabusaNet | 7.023 citra | 98,86% |
| Afzal & Lee (2027) | ShuffleUNet-Lite | 7.023 citra | 98,97% |
| **Penelitian ini** | ConvNeXt-Tiny, 384×384 | 7.200 citra, deduplikasi, split 80:20 | **98,98%** |

Selisih terhadap penelitian terdahulu berada dalam rentang ketidakpastian statistik (sekitar ±0,5% pada 1.376 citra
uji), sehingga hasil ini setara. Perbedaan versi dataset dan protokol perlu diperhatikan saat membandingkan.

## Cara menjalankan

1. Buka `01_data_preprocessing.ipynb` di Google Colab (runtime CPU cukup), lalu **Run all** dan izinkan akses
   Google Drive. Dataset diunduh otomatis. Hasilnya tersimpan di `MyDrive/brain-tumor-mri/`.
2. Buka `02_klasifikasi.ipynb`, pilih **Runtime > Change runtime type > T4 GPU**, lalu **Run all**.
   Training ketiga model membutuhkan sekitar 2 sampai 3 jam. Checkpoint disimpan ke Drive, sehingga model yang sudah
   selesai tidak dilatih ulang jika sesi terputus.

Pengaturan utama di `CFG` (Notebook 2):

| Parameter | Nilai bawaan | Keterangan |
|---|---|---|
| `protocol` | `'resplit'` | `'official'` untuk memakai pembagian bawaan dataset |
| `models` | ConvNeXt-Tiny, EfficientNetV2-S, ConvNeXt-Small | Nama model dari `timm` |
| `epochs` | 25 | ConvNeXt-Small: 20 |
| `RUN_FULL` | `True` | Melatih ulang model dengan data latih + validasi |
| `RUN_CV` | `False` | Validasi silang 5-fold |

Library utama: `torch`, `timm==1.0.11`, `albumentations==1.4.24`, `grad-cam==1.5.4`, `opencv-python`,
`scikit-learn`, `kagglehub`. Seluruhnya terpasang otomatis di sel pertama notebook.

## Struktur repositori

```
brain-tumor-mri-classification/
├── 01_data_preprocessing.ipynb    # Tahap 1-5
├── 02_klasifikasi.ipynb           # Tahap 6-15, hasil final
├── arsip_percobaan/               # Notebook hasil percobaan P1-P4
│   ├── P1_split_resmi_256.ipynb
│   ├── P2_resplit_256.ipynb
│   ├── P3_resplit_384.ipynb
│   └── P4_convnext_small_384.ipynb
├── assets/                        # Gambar untuk README
└── README.md
```

## Keterbatasan

- Dataset tidak menyediakan identitas pasien, sehingga potongan MRI dari pasien yang sama dapat berada di data latih
  dan data uji.
- Sebagian citra yang konsisten salah diklasifikasikan memiliki label yang meragukan dan perlu ditinjau ahli radiologi.
- Akurasi 95,06% pada pembagian bawaan menunjukkan model masih sensitif terhadap perbedaan sumber citra. Pengujian
  pada dataset eksternal seperti BraTS diperlukan untuk mengukur generalisasi.

## Referensi

1. M. Nickparvar, *Brain Tumor MRI Dataset*, Kaggle. https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
2. M. Akhbari dan V. Nazmdeh, "High-performance brain tumor classification via transfer learning with fully fine-tuned
   and modified CNN architectures," *Biomedical Signal Processing and Control*, vol. 131, 111652, 2027.
3. R. D. Prayogo, S. A. Karimah, dan H. Nambo, "HayabusaNet: Hybrid attention-based multiscale fusion CNN for accurate
   and efficient brain tumor classification in MRI scans," *Expert Systems with Applications*, vol. 331, 133135, 2026.
4. S. Afzal dan J.-H. Lee, "ShuffleUNet-Lite: Spatial-channel dual attention for efficient brain tumor detection,"
   *Biomedical Signal Processing and Control*, vol. 129, 111348, 2027.
5. Z. Liu dkk., "A ConvNet for the 2020s," *Proceedings of CVPR*, 2022.
6. M. Tan dan Q. V. Le, "EfficientNetV2: Smaller models and faster training," *Proceedings of ICML*, 2021.
7. R. R. Selvaraju dkk., "Grad-CAM: Visual explanations from deep networks via gradient-based localization,"
   *Proceedings of ICCV*, 2017.
