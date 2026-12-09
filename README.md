# Machine Learning Projects Repository 🚀

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Selamat datang di repositori utama kumpulan proyek praktikum **Machine Learning** yang dikembangkan oleh **Raihan Putra Nurhamsyah** (Mahasiswa Teknik Informatika, Universitas Pamulang).

Repositori ini memuat implementasi end-to-end berbagai algoritma Machine Learning dan Deep Learning, baik untuk pendekatan **Supervised Learning** (**Regresi** dan **Klasifikasi**) maupun **Unsupervised Learning** (**Clustering**). Setiap proyek disusun secara sistematis mulai dari pengumpulan data (*Data Collection*), pembersihan data (*Data Cleaning*), rekayasa fitur (*Feature Engineering*), analisis eksplorasi data (*EDA & ExDA*), pembagian data (*Data Splitting*), pemodelan (*Modelling*), hingga evaluasi performa model (*Evaluation*) dan penarikan kesimpulan.

---

## 📂 Struktur Repositori

```text
MACHINE LEARNING/
│
├── README.md                                                 # Dokumentasi utama repositori (file ini)
├── .gitignore                                                # Filter file checkpoint dan virtual environment
│
├── Medical-Insurance-Cost-Prediction-with-Linear-Progression-byRaihanPN/
│   ├── README.md                                             # Penjelasan detail proyek asuransi
│   ├── insurance.csv                                         # Dataset biaya asuransi kesehatan (1.338 baris)
│   └── prediksi-biaya-asuransi.ipynb                         # Notebook eksperimen regresi premi
│
├── SVM Klasifikasi-Prediksi-Diabetes/
│   ├── readme.md                                             # Penjelasan detail proyek klasifikasi diabetes
│   ├── diabetes.csv                                          # Pima Indians Diabetes Database (768 baris)
│   └── prediksi_diabetes_pima.ipynb                          # Notebook klasifikasi diabetes dengan SVM & ML
│
├── SVM Regresi-Prediksi-Gaji/
│   ├── latihan_sklearn_svr.md                                # Panduan materi & dokumentasi evaluasi SVR
│   ├── Salary_Data.csv                                       # Dataset pengalaman kerja & gaji (30 baris)
│   └── prediksi_gaji_svr.ipynb                               # Notebook implementasi & analisis underfitting SVR
│
├── Tensorflow Klasifikasi Kucing dan Anjing/
│   ├── README.md                                             # Penjelasan detail proyek klasifikasi kucing vs anjing
│   └── latihan_tensorflow_klasifikasi_kucing_vs_anjing.ipynb # Notebook CNN & Transfer Learning (MobileNetV2)
│
└── Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah/
    ├── README.md                                                        # Dokumentasi proyek clustering & klasifikasi transaksi bank
    ├── [Clustering]_Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah.ipynb # Notebook clustering K-Means, PCA, & interpretasi cluster
    ├── [Klasifikasi]_Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah.ipynb# Notebook klasifikasi Decision Tree, Random Forest, & GridSearchCV
    ├── data_clustering.csv                                              # Dataset terstandarisasi + kolom Target (1.945 baris)
    ├── data_clustering_inverse.csv                                      # Dataset skala asli + kolom Target (1.945 baris)
    ├── model_clustering.h5                                              # Model K-Means Clustering (k = 2)
    ├── PCA_model_clustering.h5                                          # Model K-Means pembanding berbasis PCA
    ├── decision_tree_model.h5                                           # Model klasifikasi Decision Tree
    ├── explore_RandomForest_classification.h5                           # Model klasifikasi Random Forest
    └── tuning_classification.h5                                         # Model Random Forest hasil GridSearchCV
```

---

## 📌 Ringkasan Proyek

Berikut adalah matriks komparasi dari kelima proyek yang ada di dalam repositori ini:

| No | Nama Proyek | Tipe Masalah | Dataset | Algoritma Utama | Metrik Evaluasi | Hasil Terbaik |
|:---:|---|:---:|---|---|---|:---:|
| **1** | **Prediksi Biaya Asuransi Kesehatan** | Regresi | `insurance.csv` (1.338 baris, 7 atribut) | Linear Regression, Gradient Boosting Regressor | MAE, MSE, RMSE, $R^2$ | **Gradient Boosting** ($R^2 = 0{,}876$) |
| **2** | **Klasifikasi Diabetes Pasien Pima** | Klasifikasi | `diabetes.csv` (768 baris, 8 atribut) | Support Vector Classifier (SVC), Logistic Regression, K-NN | Accuracy, Precision, Recall, F1, ROC-AUC | **Logistic Regression** (ROC-AUC: $0{,}829$) / **KNN** (Acc: $76{,}0\%$) |
| **3** | **Prediksi Gaji Karyawan (SVR)** | Regresi | `Salary_Data.csv` (30 baris, 1 atribut) | Support Vector Regression (SVR RBF), Linear Regression | MAE, MSE, RMSE, $R^2$ | Analisis Batas $C$ SVR vs. **Linear Regression** ($R^2 = 0{,}762$) |
| **4** | **Klasifikasi Gambar Kucing vs Anjing** | Klasifikasi Gambar (Deep Learning) | *Cats and Dogs* Kaggle (275 latih, 70 validasi) | CNN, Transfer Learning (MobileNetV2) | Accuracy, Precision, Recall, F1 | **MobileNetV2** (Acc: $94{,}3\%$, percobaan awal) |
| **5** | **Segmentasi & Klasifikasi Transaksi Bank (BMLP)** | Clustering & Klasifikasi | Bank Transaction Dataset (2.537 mentah, 1.945 bersih) | K-Means, PCA, Decision Tree, Random Forest, GridSearchCV | Silhouette Score, Accuracy, Precision, Recall, F1 | **K-Means** ($k=2$, Silhouette: $0{,}572$) & **DT/RF/Tuned** (Acc: $100\%$) |

---

## 🔬 Detail Setiap Proyek

### 1. 🏥 Prediksi Biaya Asuransi Kesehatan (Medical Insurance Cost)
* **Direktori:** [`Medical-Insurance-Cost-Prediction-with-Linear-Progression-byRaihanPN/`](./Medical-Insurance-Cost-Prediction-with-Linear-Progression-byRaihanPN/)
* **Deskripsi:** Memprediksi besaran biaya premi atau klaim asuransi kesehatan seseorang berdasarkan faktor demografi dan gaya hidup (`age`, `sex`, `bmi`, `children`, `smoker`, `region`).
* **Highlight Metodologi:**
  * Penanganan outlier menggunakan metode IQR pada variabel `bmi`. Outlier pada `charges` dipertahankan secara sengaja karena mencerminkan data riil nasabah perokok.
  * Standardisasi fitur numerik menggunakan `StandardScaler` dan pengkodean kategori via `LabelEncoder` dan `OneHotEncoder`.
  * Pembagian dataset 80:20 (*train-test split*).
* **Temuan Utama:**
  * Status perokok (`smoker`) memiliki korelasi tertinggi terhadap biaya ($r \approx 0{,}79$), diikuti oleh indeks massa tubuh (`bmi`) dan usia (`age`).
  * Terdapat efek interaksi non-linear yang signifikan: nasabah perokok dengan BMI tinggi mengalami lonjakan biaya eksponensial.
  * **Gradient Boosting Regressor** berhasil menangkap hubungan non-linear dengan $R^2 = 0{,}876$ (MAE: \$2.559), mengungguli Linear Regression dasar ($R^2 = 0{,}772$).

---

### 2. 🩺 Klasifikasi Diabetes Pasien Perempuan Suku Pima
* **Direktori:** [`SVM Klasifikasi-Prediksi-Diabetes/`](./SVM%20Klasifikasi-Prediksi-Diabetes/)
* **Deskripsi:** Membangun sistem diagnosis dini untuk mengklasifikasikan apakah seorang pasien terindikasi positif diabetes (`Outcome = 1`) atau negatif (`Outcome = 0`) berdasarkan data medis diagnostik.
* **Highlight Metodologi:**
  * Menangani *implicit missing values*: data bernilai `0` pada atribut fisiologis yang mustahil bernilai nol (misal `Insulin` 48,7% dan `SkinThickness` 29,6%) diubah menjadi `NaN` lalu diimputasi dengan nilai median kolom.
  * Penanganan outlier dengan pembatasan batas IQR (*capping*) agar 768 baris data dapat dimanfaatkan seutuhnya tanpa data loss.
  * Penerapan `StandardScaler` sebelum proses pemodelan klasifikasi.
* **Temuan Utama:**
  * Kadar Glukosa (*Glucose*) dan *BMI* merupakan prediktor dominan terhadap timbulnya penyakit diabetes.
  * Model **Logistic Regression** memperoleh ROC-AUC terbaik sebesar **0,829** (Akurasi 74,7%), sementara **K-Nearest Neighbors (K-NN)** dengan nilai optimal $k = 18$ mencatatkan akurasi sebesar **76,0%** (ROC-AUC 0,818).
  * Model dasar **SVC (Support Vector Classifier)** dari modul Scikit-Learn menghasilkan akurasi evaluasi sebesar **75,59%**.

---

### 3. 💼 Prediksi Gaji Berdasarkan Pengalaman Kerja (SVR vs. Linear Regression)
* **Direktori:** [`SVM Regresi-Prediksi-Gaji/`](./SVM%20Regresi-Prediksi-Gaji/)
* **Deskripsi:** Menganalisis hubungan antara lama waktu bekerja (*Years of Experience*) dengan kompensasi gaji (*Salary*) menggunakan algoritma *Support Vector Regression* (SVR) dan membedah perilakunya secara matematis.
* **Highlight Metodologi:**
  * Reshaping dimensi atribut 1D menjadi matriks 2D (`X[:, np.newaxis]`).
  * Pengujian model SVR ber-kernel Radial Basis Function (`rbf`) dengan parameter $C = 1000$ dan $\gamma = 0{,}05$.
  * Visualisasi kurva aproksimasi regresi terhadap titik sebaran data aktual menggunakan Matplotlib.
* **Temuan Utama:**
  * Korelasi data linier sangat kuat ($r = 0{,}978$).
  * Terjadi fenomena **underfitting** pada model SVR dengan konfigurasi awal: seluruh 24 koefisien dual berada tepat di batas penalti $C=1000$, sehingga deviasi prediksi tertahan di angka $\pm 24.000$ dari intercept ($67.254$), sementara rentang gaji aktual melebihi $\$122.000$.
  * Sebagai komparasi, **Linear Regression** mampu memodelkan pola data ini secara alamiah dengan $R^2 = 0{,}762$, memberikan wawasan penting mengenai pentingnya penyesuaian skala hiperparameter $C$ pada SVR.

---

### 4. 🐱 Klasifikasi Gambar Kucing vs Anjing (CNN & Transfer Learning)
* **Direktori:** [`Tensorflow Klasifikasi Kucing dan Anjing/`](./Tensorflow%20Klasifikasi%20Kucing%20dan%20Anjing/)
* **Deskripsi:** Membangun model *deep learning* untuk mengklasifikasikan gambar kucing (`cat`) dan anjing (`dog`) menggunakan dataset *Cats and Dogs* dari Kaggle (`marquis03/cats-and-dogs`) yang diunduh otomatis melalui `kagglehub`.
* **Highlight Metodologi:**
  * Normalisasi nilai piksel (`rescale=1./255`) serta augmentasi data latih menggunakan `ImageDataGenerator` (rotasi, pergeseran, *zoom*, *shear*, dan *horizontal flip*) dengan resolusi input `160×160` piksel.
  * Penanganan ketidakseimbangan kelas (180 gambar anjing vs 95 gambar kucing pada data latih) menggunakan `class_weight`.
  * Perbandingan antara arsitektur **CNN** dari nol (4 blok `Conv2D` → `BatchNormalization` → `MaxPooling2D`, `GlobalAveragePooling2D`, `Dropout`) dengan **Transfer Learning (MobileNetV2)** berbobot ImageNet yang dibekukan.
* **Temuan Utama:**
  * Pada percobaan awal (70 data validasi), model CNN dari nol cenderung menebak kelas mayoritas (akurasi $65{,}7\%$, recall kucing $0{,}00$, recall anjing $1{,}00$).
  * **MobileNetV2 (Transfer Learning)** berkinerja jauh lebih baik pada dataset berukuran kecil dan tidak seimbang, mencapai akurasi validasi **$94{,}3\%$** (recall kucing $0{,}88$, recall anjing $0{,}98$, F1 kucing $0{,}91$, F1 anjing $0{,}96$).

---

### 5. 🏦 Segmentasi & Klasifikasi Transaksi Bank (Clustering & Klasifikasi BMLP)
* **Direktori:** [`Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah/`](./Submission_Akhir_BMLP_Raihan_Putra_Nurhamsyah/)
* **Deskripsi:** Proyek akhir integrasi *Unsupervised Learning* (Clustering) dan *Supervised Learning* (Klasifikasi) pada dataset transaksi perbankan (**2.537 baris mentah**, 16 atribut) untuk membentuk segmen nasabah terlebih dahulu lalu melatih model klasifikasi berbasis label cluster (`Target`).
* **Highlight Metodologi:**
  * Pembersihan data (`dropna()`, `drop_duplicates()` menghapus 21 duplikat, drop 7 kolom ID/IP/Date), `LabelEncoder` untuk fitur kategorikal, penghapusan outlier metode IQR (**1.945 baris bersih**), `StandardScaler` pada fitur numerik, serta *quantile binning* pada `CustomerAge` (`CustomerAge_Bin`: `Muda`, `Dewasa`, `Lansia`).
  * Penentuan jumlah cluster optimal dengan `KElbowVisualizer` ($k=2$), pelatihan `KMeans`, pembandingan menggunakan reduksi dimensi `PCA` 2 komponen, serta *inverse transform* untuk interpretasi bisnis dan ekspor ke `data_clustering_inverse.csv`.
  * Klasifikasi pada `data_clustering_inverse.csv` dengan One-Hot Encoding (`pd.get_dummies`, 56 kolom), *stratified train-test split* 80:20 (`1.556` latih, `389` uji), serta pembandingan **Decision Tree**, **Random Forest**, dan **GridSearchCV** (`cv=5`).
* **Temuan Utama:**
  * **K-Means ($k=2$)** mencapai **Silhouette Score = `0,572`**, membagi nasabah menjadi **Cluster 0** (980 transaksi; dominan usia `Dewasa`, profesi `Doctor`, lokasi `Charlotte`, rata-rata saldo `5.142,17`) dan **Cluster 1** (965 transaksi; dominan usia `Muda`, profesi `Student`, lokasi `Tucson`, rata-rata nominal transaksi `258,15`).
  * Pada data uji (389 sampel), ketiga model klasifikasi (**Decision Tree**, **Random Forest**, dan **GridSearchCV Tuned Random Forest**) mencapai **Accuracy `1,00`**, **Precision `1,00`**, **Recall `1,00`**, dan **F1-Score `1,00`**.

---

## 💻 Cara Menjalankan Proyek Secara Lokal

### Prasyarat
Pastikan Anda telah menginstal **Python 3.8+** dan Git di perangkat Anda.

### 1. Kloning Repositori
```bash
git clone https://github.com/raihanputra7/Machine-Learning-Projects-Repository.git
cd Machine-Learning-Projects-Repository
```

### 2. Membuat Virtual Environment (Opsional tapi Direkomendasikan)
```bash
python -m venv venv
# Di Windows:
.\venv\Scripts\activate
# Di Linux/macOS:
source venv/bin/activate
```

### 3. Menginstal Dependensi
```bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter tensorflow kagglehub yellowbrick joblib
```

### 4. Menjalankan Jupyter Notebook
```bash
jupyter notebook
```
Buka salah satu folder proyek dan jalankan berkas `.ipynb` secara berurutan (*Run All Cells*).

---

## 🛠️ Teknologi dan Pustaka yang Digunakan
* **Bahasa Pemrograman:** [Python](https://www.python.org/)
* **Manipulasi & Analisis Data:** [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
* **Visualisasi Data:** [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)
* **Machine Learning:** [Scikit-Learn](https://scikit-learn.org/), [Yellowbrick](https://www.scikit-yb.org/), [Joblib](https://joblib.readthedocs.io/)
* **Deep Learning:** [TensorFlow](https://www.tensorflow.org/) / Keras
* **Dataset Loader:** `kagglehub`
* **Lingkungan Eksperimen:** [Jupyter Notebook](https://jupyter.org/), Google Colaboratory

---

## 👤 Profil Penulis

* **Nama:** Raihan Putra Nurhamsyah
* **Program Studi:** S1 Teknik Informatika
* **Institusi:** Universitas Pamulang
* **GitHub:** [@raihanputra7](https://github.com/raihanputra7)
* **Email:** [raihanputran7@gmail.com](mailto:raihanputran7@gmail.com)

---
*Dibuat untuk keperluan dokumentasi akademik, eksplorasi Machine Learning, dan portofolio data science.*
