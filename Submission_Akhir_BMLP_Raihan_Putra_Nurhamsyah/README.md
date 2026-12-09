# Segmentasi & Klasifikasi Transaksi Perbankan (Clustering & Classification BMLP) 🏦

Proyek ini merupakan submission akhir kelas **Belajar Machine Learning untuk Pemula (Dicoding)** oleh **Raihan Putra Nurhamsyah** (S1 Teknik Informatika, Universitas Pamulang), yang menggabungkan pendekatan **Unsupervised Learning (Clustering)** dan **Supervised Learning (Klasifikasi)** secara end-to-end pada dataset transaksi perbankan.

---

## 📂 Struktur Folder Proyek

```text
Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah/
├── README.md                                                        # Dokumentasi proyek ini
├── [Clustering]_Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah.ipynb # Notebook EDA, preprocessing, K-Means, PCA, & interpretasi
├── [Klasifikasi]_Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah.ipynb# Notebook klasifikasi (Decision Tree, Random Forest, GridSearchCV)
├── data_clustering.csv                                              # Dataset terstandarisasi + kolom label Target (1.945 baris)
├── data_clustering_inverse.csv                                      # Dataset skala asli (inverse transform) + Target (1.945 baris)
├── model_clustering.h5                                              # Model K-Means Clustering (k = 2)
├── PCA_model_clustering.h5                                          # Model K-Means pembanding pada fitur PCA (2 komponen)
├── decision_tree_model.h5                                           # Model klasifikasi Decision Tree
├── explore_RandomForest_classification.h5                           # Model klasifikasi Random Forest
└── tuning_classification.h5                                         # Model Random Forest hasil hyperparameter tuning (GridSearchCV)
```

---

## 🔍 Tahap 1: Unsupervised Learning — Clustering

### Dataset & Pra-Pemrosesan
* **Sumber Dataset:** Modifikasi *Bank Transaction Dataset for Fraud Detection* (**2.537 baris**, **16 kolom**).
* **Pembersihan Data:**
  * Menghapus baris dengan *missing values* menggunakan `dropna()` dan menghapus **21** data duplikat menggunakan `drop_duplicates()`.
  * Menghapus 7 kolom identitas, alamat IP, dan tanggal (`TransactionID`, `AccountID`, `DeviceID`, `IP Address`, `MerchantID`, `PreviousTransactionDate`, `TransactionDate`), menyisakan 9 fitur prediktor.
  * Melakukan encoding fitur kategorikal (`TransactionType`, `Location`, `Channel`, `CustomerOccupation`) menggunakan `LabelEncoder()`.
  * Menghapus *outlier* pada fitur numerik menggunakan metode IQR sehingga tersisa **1.945 baris data bersih**.
  * Melakukan standarisasi fitur numerik (`TransactionAmount`, `CustomerAge`, `TransactionDuration`, `LoginAttempts`, `AccountBalance`) dengan `StandardScaler()`.
  * Melakukan *quantile binning* (`pd.qcut`) pada `CustomerAge` menjadi kolom baru `CustomerAge_Bin` (`Muda`, `Dewasa`, `Lansia`) lalu di-encode dengan `LabelEncoder()`.

### Pemodelan & Evaluasi Clustering
* **Penentuan Jumlah Cluster:** `KElbowVisualizer` (rentang $k = 2\text{--}10$, metrik `silhouette`) merekomendasikan **$k = 2$** sebagai jumlah cluster optimal.
* **Model Utama:** `KMeans(n_clusters=2, random_state=42)` menghasilkan **Silhouette Score = `0,572`** (`0.5720739691275379`), disimpan ke [`model_clustering.h5`](./model_clustering.h5).
* **Model Pembanding:** Reduksi dimensi dengan `PCA(n_components=2)` diikuti `KMeans(n_clusters=2, random_state=42)`, disimpan ke [`PCA_model_clustering.h5`](./PCA_model_clustering.h5).
* **Hasil Ekspor:** Label cluster disimpan ke kolom `Target` pada [`data_clustering.csv`](./data_clustering.csv) dan versi skala aslinya (`inverse_transform`) ke [`data_clustering_inverse.csv`](./data_clustering_inverse.csv).

### Ringkasan Karakteristik Cluster (Setelah Inverse Transform)

| Metrik / Fitur | Cluster 0 (`980` transaksi) | Cluster 1 (`965` transaksi) |
|---|---|---|
| **Persona** | Nasabah Profesional Mapan / Dewasa | Nasabah Muda / Mahasiswa Aktif |
| **`TransactionAmount` (mean \| min–max)** | `255.55` (`0.32 – 903.19`) | `258.15` (`0.26 – 889.01`) |
| **`CustomerAge` (mean \| min–max)** | `45.06` tahun (`18.00 – 80.00`) | `44.33` tahun (`18.00 – 80.00`) |
| **`TransactionDuration` (mean \| min–max)** | `121.12` detik (`10.00 – 300.00`) | `117.30` detik (`10.00 – 299.00`) |
| **`LoginAttempts` (mean \| min–max)** | `1.00` (`1.00 – 1.00`) | `1.00` (`1.00 – 1.00`) |
| **`AccountBalance` (mean \| min–max)** | `5,142.17` (`117.98 – 14,942.78`) | `5,058.81` (`102.20 – 14,977.99`) |
| **Modus `TransactionType` / `Channel`** | `Debit` / `Branch` | `Debit` / `Branch` |
| **Modus `CustomerOccupation`** | `Doctor` | `Student` |
| **Modus `Location` / `CustomerAge_Bin`** | `Charlotte` / `Dewasa` | `Tucson` / `Muda` |

---

## 🤖 Tahap 2: Supervised Learning — Klasifikasi

### Persiapan Data
* Menggunakan [`data_clustering_inverse.csv`](./data_clustering_inverse.csv) (**1.945 baris**) dengan kolom `Target` sebagai label.
* Menerapkan **One-Hot Encoding** (`pd.get_dummies(..., drop_first=True)`) pada fitur kategorikal sehingga menghasilkan **56 kolom** fitur & target.
* Membagi dataset secara terstratifikasi (`train_test_split`, `test_size=0.2`, `random_state=42`, `stratify=y`) menjadi **1.556 data latih** dan **389 data uji** (`196` kelas `0`, `193` kelas `1`).

### Hasil Evaluasi pada Testing Set (`X_test`, 389 sampel)

| Model | File Tersimpan | Accuracy | Precision | Recall | F1-Score |
|---|---|---:|---:|---:|---:|
| **Decision Tree** (`random_state=42`) | [`decision_tree_model.h5`](./decision_tree_model.h5) | `1.00` | `1.00` | `1.00` | `1.00` |
| **Random Forest** (`random_state=42`) | [`explore_RandomForest_classification.h5`](./explore_RandomForest_classification.h5) | `1.00` | `1.00` | `1.00` | `1.00` |
| **GridSearchCV Random Forest** (`cv=5`) | [`tuning_classification.h5`](./tuning_classification.h5) | `1.00` | `1.00` | `1.00` | `1.00` |

---

## 💻 Cara Menjalankan Secara Lokal

Disarankan menggunakan versi pustaka berikut agar kompatibel dengan model `.h5` yang tersimpan:

```bash
pip install scikit-learn==1.7.0 pandas==2.2.3 yellowbrick==1.5 seaborn matplotlib joblib jupyter
jupyter notebook
```

Jalankan [`[Clustering]_Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah.ipynb`](./%5BClustering%5D_Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah.ipynb) terlebih dahulu untuk menghasilkan file CSV dan model clustering, lalu jalankan [`[Klasifikasi]_Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah.ipynb`](./%5BKlasifikasi%5D_Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah.ipynb).
