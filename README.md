# Proyek Machine Learning: Klasifikasi dan Clustering

## 📖 Pendahuluan

Proyek ini adalah implementasi komprehensif dari dua teknik utama dalam pembelajaran mesin: **Klasifikasi (Supervised Learning)** dan **Clustering (Unsupervised Learning)**. Menggunakan data tabular yang telah dibersihkan dan diolah, proyek ini bertujuan untuk menganalisis perilaku transaksi nasabah bank guna meningkatkan efisiensi operasional, deteksi anomali, dan strategi pemasaran yang lebih tepat sasaran.

Proyek ini dikembangkan sebagai bagian dari pembelajaran praktis dalam kursus **Belajar Machine Learning untuk Pemula (BMLP)**, dengan fokus pada penerapan algoritma machine learning pada data keuangan. Data yang digunakan adalah dataset sintetis yang mensimulasikan catatan transaksi nasabah bank, mencakup fitur demografis, perilaku transaksi, dan atribut keuangan. Proyek ini bertujuan untuk memberikan wawasan berharga bagi industri perbankan, seperti meningkatkan akurasi pelaporan transaksi, mengidentifikasi segmen pelanggan, dan mendeteksi risiko.

Dengan pendekatan ini, proyek ini tidak hanya mendemonstrasikan kemampuan teknis dalam membangun model ML, tetapi juga menunjukkan bagaimana machine learning dapat diterapkan untuk memecahkan masalah dunia nyata di sektor keuangan.

## 📂 Struktur Proyek

```
machine-learning-bmlp-projects/
│
├── [Klasifikasi]_Submission_Akhir_BMLP_SuryaHanjaya.ipynb  # Notebook untuk proyek klasifikasi
├── [Clustering]_Submission_Akhir_BMLP_SuryaHanjaya.ipynb   # Notebook untuk proyek clustering
├── README.md                                               # Dokumentasi proyek (file ini)
└── requirements.txt                                        # Daftar dependensi Python
```

## 🧠 Proyek 1: Klasifikasi – Prediksi Status Transaksi Nasabah

### 🎯 Tujuan
Membangun model prediktif untuk mengklasifikasikan jenis transaksi nasabah bank (misalnya: Debit, Credit, Transfer) berdasarkan fitur perilaku dan demografi. Tujuan utama adalah:
- Membantu sistem keuangan mengenali pola transaksi otomatis.
- Meningkatkan akurasi sistem pelaporan dan deteksi anomali.
- Mengurangi risiko fraud dengan identifikasi transaksi yang tidak biasa.

Proyek ini relevan untuk bank yang ingin mengoptimalkan proses verifikasi transaksi dan meningkatkan keamanan.

### 📊 Deskripsi Data
Dataset yang digunakan adalah data sintetis yang mensimulasikan catatan transaksi nasabah bank. Data ini mencakup kombinasi fitur numerik dan kategorikal, dengan total sekitar ribuan sampel. Kolom utama meliputi:
- **Jenis Transaksi** (target label: Debit, Credit, Transfer, dll.) – Variabel target untuk klasifikasi.
- **Umur** – Usia nasabah (numerik).
- **Pendapatan** – Pendapatan tahunan nasabah (numerik).
- **Saldo** – Saldo rekening saat ini (numerik).
- **Tipe Akun** – Jenis akun (kategorikal: e.g., Tabungan, Giro).
- **Metode Pembayaran** – Cara pembayaran (kategorikal: e.g., Online, ATM).
- **Frekuensi Transaksi** – Jumlah transaksi per bulan (numerik).
- **Variabel lainnya** – Seperti status pekerjaan, lokasi, dll. (kategorikal).

Data ini telah dibersihkan dari missing values dan outlier, sehingga siap untuk analisis. Preprocessing sangat penting karena adanya campuran tipe data.

### ⚙️ Langkah Analisis

#### Preprocessing dan Encoding
- **Identifikasi Kolom**: Memisahkan fitur numerik (e.g., Umur, Saldo) dan kategorikal (e.g., Tipe Akun).
- **Scaling Numerik**: Menggunakan `StandardScaler` untuk menstandarisasi fitur numerik agar memiliki mean 0 dan variansi 1.
- **One-Hot Encoding**: Mengonversi fitur kategorikal menjadi biner menggunakan `OneHotEncoder`.
- **Pipeline Otomatis**: Menggunakan `ColumnTransformer` dari Scikit-Learn untuk mengotomatisasi proses preprocessing.

#### Model yang Dilatih
Empat algoritma klasifikasi diuji:
- **Decision Tree**: Model pohon keputusan sederhana, mudah diinterpretasi.
- **Random Forest**: Ensemble dari banyak decision tree, robust terhadap overfitting.
- **Support Vector Machine (SVM)**: Efektif untuk data berdimensi tinggi dengan kernel trick.
- **Logistic Regression**: Model linier probabilistik, cepat dan interpretable.

#### Evaluasi
- **Metrik**: Akurasi, Precision, Recall, F1-score untuk menilai performa pada setiap kelas.
- **Validasi**: Menggunakan train-test split (80-20) untuk menghindari overfitting.

#### Hyperparameter Tuning
- Dilakukan pada Random Forest menggunakan `GridSearchCV`.
- Parameter yang di-tune: `n_estimators`, `max_depth`, `min_samples_split`.
- Tujuan: Meningkatkan F1-score dengan menemukan kombinasi optimal.

#### Feature Selection
Tiga metode untuk memilih fitur terbaik:
- **Random Forest Feature Importance**: Mengukur kontribusi fitur berdasarkan impurity reduction.
- **Recursive Feature Elimination (RFE)**: Iteratif menghapus fitur kurang penting.
- **SelectKBest dengan Mutual Information**: Memilih fitur berdasarkan dependensi mutual dengan target.

#### Imbalance Handling
- **Deteksi**: Menganalisis distribusi kelas target (e.g., kelas minoritas seperti "Transfer").
- **Penanganan**:
  - `class_weight='balanced'` pada Logistic Regression untuk menyesuaikan bobot kelas.
  - Oversampling dengan SMOTE (Synthetic Minority Oversampling Technique) dari Imbalanced-Learn untuk menghasilkan sampel sintetis pada kelas minoritas.

### 📈 Hasil dan Insight
- **Model Terbaik**: Random Forest setelah tuning, dengan F1-score > 90% pada data test.
- **Konsistensi**: Model stabil dalam mengenali pola transaksi, dengan akurasi tinggi di semua kelas.
- **Fitur Penting**: Frekuensi Transaksi, Tipe Akun, dan Saldo memiliki dampak terbesar.
- **Dampak Imbalance Handling**: SMOTE meningkatkan recall pada kelas minoritas, mengurangi bias model.

## 🔍 Proyek 2: Clustering – Segmentasi Nasabah Berdasarkan Perilaku Transaksi

### 🎯 Tujuan
Mengelompokkan nasabah ke dalam segmen berdasarkan perilaku transaksi menggunakan unsupervised learning. Manfaat untuk bank:
- **Identifikasi Segmen Potensial**: Menargetkan pelanggan high-value.
- **Strategi Pemasaran**: Personalisasi kampanye berdasarkan segmen.
- **Deteksi Risiko**: Mengidentifikasi pelanggan berisiko (e.g., transaksi tidak aktif atau mencurigakan).

Proyek ini membantu bank dalam customer analytics dan risk management.

### 📊 Deskripsi Data
Dataset serupa dengan proyek klasifikasi, namun fokus pada fitur perilaku tanpa label target. Atribut utama:
- **Rata-rata Jumlah Transaksi per Bulan** (numerik).
- **Nilai Transaksi Rata-rata** (numerik).
- **Frekuensi Penggunaan Metode Pembayaran** (numerik).
- **Durasi Akun Aktif** (numerik, dalam bulan).
- **Status Keanggotaan** (numerik, e.g., skor loyalitas).

Data ini sepenuhnya numerik dan tidak memiliki label, ideal untuk clustering.

### ⚙️ Langkah Analisis

#### Preprocessing
- **Normalisasi**: Menggunakan `StandardScaler` untuk menstandarisasi semua fitur numerik.

#### Reduksi Dimensi
- **PCA (Principal Component Analysis)**: Mengurangi dimensi data ke 2 komponen utama untuk visualisasi dan efisiensi.

#### Clustering Methods
- **K-Means**: Algoritma centroid-based; menemukan pusat cluster optimal menggunakan Elbow Method (untuk jumlah cluster) dan Silhouette Score (untuk kualitas).
- **Hierarchical Clustering**: Membentuk dendrogram hierarki; cocok untuk struktur nested.
- **DBSCAN**: Density-based; mendeteksi outlier dan cluster berdasarkan kepadatan data.

#### Evaluasi
- **Metrik**: Inertia (untuk K-Means), Silhouette Score (untuk semua metode).
- **Visualisasi**: Plot cluster dalam ruang 2D menggunakan PCA.

### 📈 Hasil dan Insight
- **Metode Terbaik**: K-Means dengan 3 cluster, memberikan segmentasi yang seimbang.
- **Segmen Pelanggan**:
  - **Cluster A**: Transaksi aktif, saldo besar, loyal (high-value customers).
  - **Cluster B**: Transaksi moderat, frekuensi sedang (medium engagement).
  - **Cluster C**: Transaksi jarang, cenderung tidak aktif (at-risk customers).
- **Aplikasi**: Digunakan untuk strategi retensi pelanggan dan profiling risiko.

## 🧩 Tech Stack dan Metode

Proyek ini menggunakan ekosistem Python untuk machine learning. Berikut detail tech stack dan metode:

| Kategori              | Teknologi / Metode                                                                 |
|-----------------------|------------------------------------------------------------------------------------|
| **Bahasa**            | Python 3.12 – Bahasa utama untuk scripting dan analisis data.                      |
| **Machine Learning**  | Scikit-Learn – Library utama untuk algoritma ML (klasifikasi, clustering, preprocessing). |
| **Data Handling**     | Pandas (manipulasi DataFrame), NumPy (operasi array numerik).                     |
| **Feature Engineering**| ColumnTransformer (pipeline preprocessing), OneHotEncoder (encoding kategorikal), StandardScaler (scaling). |
| **Model Optimization**| GridSearchCV (hyperparameter tuning), Feature Selection (RFE, SelectKBest dengan Mutual Information). |
| **Imbalance Handling**| Imbalanced-Learn (SMOTE untuk oversampling).                                       |
| **Clustering**        | KMeans, HierarchicalClustering, DBSCAN – Algoritma clustering dari Scikit-Learn. |
| **Visualisasi**       | Matplotlib (plot dasar), Seaborn (visualisasi statistik).                          |
| **Lingkungan**        | Jupyter Notebook – Untuk eksplorasi interaktif dan dokumentasi kode.              |

Metode ini dipilih karena robust, scalable, dan sesuai untuk data tabular. Scikit-Learn menyediakan implementasi efisien, sementara Imbalanced-Learn menangani masalah data tidak seimbang yang umum di klasifikasi.

## ⚙️ Cara Menjalankan

1. **Clone Repositori**:
   ```bash
   git clone https://github.com/suryahanjaya/machine-learning-bmlp-projects.git
   cd machine-learning-bmlp-projects
   ```

2. **Install Dependensi**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

4. **Buka Notebook**:
   - `[Klasifikasi]_Submission_Akhir_BMLP_SuryaHanjaya.ipynb` untuk proyek klasifikasi.
   - `[Clustering]_Submission_Akhir_BMLP_SuryaHanjaya.ipynb` untuk proyek clustering.

## 📞 Kontak dan Sosial Media

Hubungi saya untuk pertanyaan atau kolaborasi:

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/surya-hanjaya/)
[![GitHub](https://img.shields.io/badge/GitHub-333333?style=for-the-badge&logo=github&logoColor=white)](https://github.com/suryahanjaya)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?style=for-the-badge&logo=instagram&logoColor=white)](https://www.instagram.com/h4njy/)
