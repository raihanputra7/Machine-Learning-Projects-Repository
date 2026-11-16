# Latihan SKLearn SVR

> Kode program yang akan disajikan di sini bisa diunduh di tautan berikut ini. Silakan buat salinan dari kode ini dan jalankan di Google Colab Anda.

## Tujuan

Setelah mengenal *Support Vector Regression*, kita akan belajar menerapkan teknik tersebut ke dalam model ML dengan library SKLearn.

## Tahapan Latihan

Tahapan pada latihan kali ini adalah sebagai berikut:

1. Ubah data menjadi Dataframe.
2. Pisahkan atribut dan label.
3. Latih model SVR.
4. Buat plot dari model.

## Codelab

Dataset yang akan kita gunakan adalah data tentang lama kerja seseorang dan gajinya. Dataset ini dapat diunduh pada tautan berikut: [Salary_Data.csv](#).

Setelah mengunggah dataset yang sudah di-*unzip* pada Google Colaboratory, pada *cell* pertama notebook kita impor library dasar yang dibutuhkan. Jangan lupa untuk mengubah berkas csv dari dataset menjadi dataframe Pandas.

```python
import pandas as pd

# membaca dataset dan mengubahnya menjadi dataframe
data = pd.read_csv('Salary_Data.csv')
```

Selanjutnya kita bisa melihat apakah terdapat *missing value* pada dataset dengan fungsi `.info()`. Keluaran dari *cell* di bawah menunjukkan bahwa tidak ada *missing value* pada dataset.

```python
data.info()
```

**Output (`data.info()`):**

```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 30 entries, 0 to 29
Data columns (total 2 columns):
 #   Column           Non-Null Count  Dtype  
---  ------           --------------  -----  
 0   YearsExperience  30 non-null     float64
 1   Salary           30 non-null     float64
dtypes: float64(2)
memory usage: 608.0 bytes
```

Selanjutnya kita tampilkan 5 baris pertama dari dataframe.

```python
data.head()
```

Kemudian kita pisahkan antara atribut dan label yang ingin diprediksi. Ketika hanya terdapat satu atribut pada dataframe, maka atribut tersebut perlu diubah bentuknya agar bisa diterima oleh model dari library SKLearn. Untuk mengubah bentuk atribut kita membutuhkan library numpy.

```python
import numpy as np

# memisahkan atribut dan label
X = data['YearsExperience']
y = data['Salary']

# mengubah bentuk atribut
X = np.array(X)
X = X[:, np.newaxis]
```

Berikutnya kita buat objek *support vector regression* dan di sini kita akan mencoba menggunakan parameter `C = 1000`, `gamma = 0.05`, dan kernel `'rbf'`. Setelah model dibuat kita akan melatih model dengan fungsi `fit` pada data.

```python
from sklearn.svm import SVR

# membangun model dengan parameter C, gamma, dan kernel
model  = SVR(C=1000, gamma=0.05, kernel='rbf')

# melatih model dengan fungsi fit
model.fit(X,y)
```

Terakhir kita bisa memvisualisasikan bagaimana model SVR kita menyesuaikan terhadap pola yang terdapat pada data menggunakan library matplotlib.

```python
import matplotlib.pyplot as plt

# memvisualisasikan model
plt.scatter(X, y)
plt.plot(X, model.predict(X))
```

**Output Visualisasi (`matplotlib`):**

> *[Grafik Scatter Plot & Kurva SVR: Sumbu X (YearsExperience dari ~1 hingga 10.5) dan Sumbu Y (Salary dari ~40000 hingga 120000). Titik-titik biru menunjukkan sebaran data aktual yang naik secara linear, sedangkan garis kurva prediksi SVR hanya mengikuti pola di bagian bawah hingga tengah (sekitar nilai 60000–75000) dan melandai di bagian atas.]*

Hasil visualisasi menunjukkan bahwa model yang kita kembangkan, belum mampu menyesuaikan terhadap pola pada data dengan baik. Nah, pada modul berikutnya kita akan mencoba meningkatkan performa model kita dengan menggunakan *grid search*.

Struktur notebook

Urutan bab dan gaya penjelasannya mengikuti prediksi_diabetes_pima.ipynb: setiap cell kode didahului cell markdown “Penjelasan.” yang menjelaskan fungsi cell dan membaca outputnya.

Pengenalan Data dan ML (tujuan dan 4 tahapan dari latihan_sklearn_svr.md)
Data Collecting
Data Loading
Cleaning dan Transformation (4.1 sampai 4.7)
EDA dan ExDA (5.1 sampai 5.5)
Data Splitting
Modelling
Evaluasi Model
Penyimpanan Data dan Model
Kesimpulan dan Referensi

Isi yang mengikuti materi

Model utamanya SVR dengan C=1000, gamma=0.05, kernel='rbf'.
Atribut YearsExperience diubah bentuknya dengan X[:, np.newaxis], lalu kurva SVR diplot.
Hasilnya sama dengan materi: model belum cocok dengan pola data, dan kurvanya melandai di bagian atas.

Penyesuaian karena ini regresi dengan satu atribut

Metrik: Evaluasi memakai MAE, MSE, RMSE, dan R², bukan accuracy dan ROC.
Seleksi fitur: Tahap ini dilewati dan diberi catatan, karena hanya ada satu atribut.
Standardisasi dan encoding: Dua tahap ini hanya didemonstrasikan. Model dilatih pada skala asli supaya sebanding dengan materi.
Kolom tambahan: Kolom Kategori Pengalaman dan Kelompok Gaji hanya untuk EDA. Ambang 3 dan 7 tahun saya tetapkan sendiri, dan itu disebut di notebook.

Hasil utama

Korelasi lama kerja dan gaji 0,978. Data bersih: tidak ada missing value, outlier, maupun duplikat.
SVR: R² uji −0,611, R² latih 0,290, dan MAE uji 15.572.
Penyebab underfitting: Seluruh 24 koefisien dual SVR berada di batas C. Akibatnya prediksi tidak bisa menyimpang lebih dari 24.000 dari intercept 67.254, padahal gaji mencapai 122.391. Jadi C=1000 terlalu kecil untuk skala Salary.
Linear Regression: Saya tambahkan sebagai pembanding (R² uji 0,762). Ini tidak ada di materi, jadi hapus bagian 7.3 dan barisnya di bagian 8 jika tidak diperlukan.