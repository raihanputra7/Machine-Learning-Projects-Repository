# Machine Learning Projects Repository 🚀

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Selamat datang di repositori utama kumpulan proyek praktikum **Machine Learning** yang dikembangkan oleh **Raihan Putra Nurhamsyah** (Mahasiswa Teknik Informatika, Universitas Pamulang).

Repositori ini memuat implementasi end-to-end berbagai algoritma Machine Learning terawasi (*Supervised Learning*), baik untuk permasalahan **Regresi** maupun **Klasifikasi**. Setiap proyek disusun secara sistematis mulai dari pengumpulan data (*Data Collection*), pembersihan data (*Data Cleaning*), rekayasa fitur (*Feature Engineering*), analisis eksplorasi data (*EDA & ExDA*), pembagian data (*Data Splitting*), pemodelan (*Modelling*), hingga evaluasi performa model (*Evaluation*) dan penarikan kesimpulan.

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
└── SVM Regresi-Prediksi-Gaji/
    ├── latihan_sklearn_svr.md                                # Panduan materi & dokumentasi evaluasi SVR
    ├── Salary_Data.csv                                       # Dataset pengalaman kerja & gaji (30 baris)
    └── prediksi_gaji_svr.ipynb                               # Notebook implementasi & analisis underfitting SVR
```

---

## 📌 Ringkasan Proyek

Berikut adalah matriks komparasi dari ketiga proyek yang ada di dalam repositori ini:

| No | Nama Proyek | Tipe Masalah | Dataset | Algoritma Utama | Metrik Evaluasi | Hasil Terbaik |
|:---:|---|:---:|---|---|---|:---:|
| **1** | **Prediksi Biaya Asuransi Kesehatan** | Regresi | `insurance.csv` (1.338 baris, 7 atribut) | Linear Regression, Gradient Boosting Regressor | MAE, MSE, RMSE, $R^2$ | **Gradient Boosting** ($R^2 = 0{,}876$) |
| **2** | **Klasifikasi Diabetes Pasien Pima** | Klasifikasi | `diabetes.csv` (768 baris, 8 atribut) | Support Vector Classifier (SVC), Logistic Regression, K-NN | Accuracy, Precision, Recall, F1, ROC-AUC | **Logistic Regression** (ROC-AUC: $0{,}829$) / **KNN** (Acc: $76{,}0\%$) |
| **3** | **Prediksi Gaji Karyawan (SVR)** | Regresi | `Salary_Data.csv` (30 baris, 1 atribut) | Support Vector Regression (SVR RBF), Linear Regression | MAE, MSE, RMSE, $R^2$ | Analisis Batas $C$ SVR vs. **Linear Regression** ($R^2 = 0{,}762$) |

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

## 💻 Cara Menjalankan Proyek Secara Lokal

### Prasyarat
Pastikan Anda telah menginstal **Python 3.8+** dan Git di perangkat Anda.

### 1. Kloning Repositori
```bash
git clone https://github.com/raihanputra7/Medical-Insurance-Cost-Prediction-with-Linear-Progression-byRaihanPN.git
cd Medical-Insurance-Cost-Prediction-with-Linear-Progression-byRaihanPN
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
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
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
* **Machine Learning:** [Scikit-Learn](https://scikit-learn.org/)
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
