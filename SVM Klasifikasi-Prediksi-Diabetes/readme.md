Notebook diabetes sudah saya tulis ulang jadi prediksi-diabetes-pima.ipynb. Seluruh isinya berbahasa Indonesia dan langkahnya sama dengan notebook asuransi. Sudah saya jalankan dari awal sampai akhir tanpa error.

Urutan langkahnya

Pengenalan data dan ML. Latar belakang suku Pima, obesitas, dan lipatan kulit saya terjemahkan. Karena targetnya kategori (0 atau 1), kasusnya klasifikasi.
Data Collecting dan 3. Data Loading.
Data Cleaning dan Transformation: info, missing value, outlier, duplikat, rekayasa fitur (status gizi, hasil glukosa, persentil lipatan kulit), standardisasi, dan encoding.
EDA dan ExDA, termasuk analisis dari sudut pandang ahli gizi.
Data Splitting.
Modelling.
Evaluasi.
Penyimpanan model, lalu kesimpulan dan referensi.

Setiap cell kode punya penjelasan 1–2 paragraf di atasnya, seperti notebook asuransi. Angka di penjelasan diambil dari hasil eksekusi.

Yang saya ubah dari notebook asli

Missing value: dataset ini menandai data hilang dengan angka 0 (Insulin 48,7%, SkinThickness 29,6%). Nol itu saya ubah jadi NaN lalu diisi median, sehingga 768 baris tetap dipakai. Notebook asli hanya memakai 392 baris yang lengkap.
Outlier: 393 dari 768 baris punya outlier, jadi di sini dipotong ke batas IQR (capping), tidak dihapus seperti di notebook asuransi.
Model: saya batasi ke 2 algoritma, Logistic Regression dan KNN, seperti keputusanmu di notebook asuransi. Naive Bayes dari notebook asli saya buang. Kalau kamu mau, bisa saya tambahkan lagi.
Metrik evaluasi: karena klasifikasi, yang dipakai accuracy, precision, recall, F1, dan ROC-AUC, bukan MAE/MSE/R². Statsmodels dan RFECV dari notebook asli tetap ada.
Kode usang dan bug:
sklearn.cross_validation dan grid_scores_ sudah tidak ada di scikit-learn terbaru.
Syarat glukosa memakai & sehingga hasilnya keliru.
skew(axis=1) seharusnya per kolom.
Sumbu kurva precision-recall tertukar.
Nilai k KNN yang tadinya ditulis manual sekarang dipilih otomatis, dan pencarian k hanya memakai data latih supaya data uji tidak bocor.

Hasil utama

Logistic Regression terbaik dengan ROC-AUC 0,829 dan akurasi 0,747. KNN (k = 18) akurasinya 0,760 dan ROC-AUC 0,818.
Glukosa adalah faktor terkuat, disusul BMI. Sebanyak 259 dari 268 penderita (96,6%) kelebihan berat badan atau obesitas, tetapi separuhnya justru punya glukosa normal pada tes OGTT.
Recall kelas diabetes masih di bawah 0,5, jadi model ini belum layak jadi alat skrining tunggal. Data ujinya cuma 154 baris, sehingga selisih kecil antarmodel jangan dianggap pasti.

Latihan SKLearn SVM untuk KlasifikasiUntuk memulai codelab ini, silakan unduh dataset dari tautan berikut ini: diabetes.csv.Lalu, buat notebook baru pada akun Google Colab Anda.TujuanSekarang saatnya kita mencoba menggunakan model SVM yang tersedia di library SKLearn untuk menyelesaikan masalah klasifikasi. Dataset yang akan digunakan pada latihan kali ini adalah Pima Indian Diabetes Database dari National Institute of Diabetes and Digestive and Kidney Diseases.Tahapan LatihanDataset berisi 8 kolom atribut dan 1 kolom label yang berisi 2 kelas yaitu 1 dan 0. Angka 1 menandakan bahwa orang tersebut positif diabetes dan 0 menandakan sebaliknya. Terdapat 768 sampel yang merupakan 768 pasien perempuan keturunan suku Indian Pima.Model machine learning yang akan kita buat bertujuan untuk mengklasifikasikan apakah seorang pasien positif diabetes atau tidak.Tahapan latihan kali ini adalah:Ubah data ke dalam Dataframe.Bagi dataset.Lakukan standarisasi.Buat dan latih model.Evaluasi model.CodelabTahap pertama yang perlu dilakukan adalah mengunduh dataset. Klik tautan diabetes.csv di atas. Unggah dataset yang sudah diunduh ke dalam penyimpanan sesi dari Google Colab.Pertama-tama, kita buat berkas baru pada Google Colab dan beri nama modul 3 svm, kemudian unduh dataset dan unggah berkas dataset ke Google Colab.Jika Anda menggunakan Colaboratory, silakan buka tab Files di sebelah kiri jendela Colab, kemudian klik tombol Upload dan pilih berkas diabetes.csv (sehingga berada pada path /content/diabetes.csv atau di samping folder sample_data).Kemudian, impor library pandas dan ubah dataset menjadi dataframe dengan kode berikut:import pandas as pd

# membaca dataset dan mengubahnya menjadi dataframe
df = pd.read_csv('diabetes.csv')
Setelah menjadi dataframe, kita bisa melihat 5 baris pertama dari dataset. Untuk melihatnya, kita dapat menjalankan fungsi df.head() seperti di bawah:df.head()
Output Tabel (df.head()):PregnanciesGlucoseBloodPressureSkinThicknessInsulinBMIDiabetesPedigreeFunctionAgeOutcome061487235033.60.62750111856629026.60.35131028183640023.30.672321318966239428.10.16721040137403516843.12.288331Hal paling penting selanjutnya adalah kita perlu mengecek apakah terdapat nilai-nilai yang hilang (missing values) pada dataset serta apakah ada atribut yang bukan berisi bilangan numerik. Kita bisa melakukan ini dengan memanggil fungsi .info() pada dataframe.df.info()
Output (df.info()):<class 'pandas.core.frame.DataFrame'>
RangeIndex: 768 entries, 0 to 767
Data columns (total 9 columns):
 #   Column                    Non-Null Count  Dtype  
---  ------                    --------------  -----  
 0   Pregnancies               768 non-null    int64  
 1   Glucose                   768 non-null    int64  
 2   BloodPressure             768 non-null    int64  
 3   SkinThickness             768 non-null    int64  
 4   Insulin                   768 non-null    int64  
 5   BMI                       768 non-null    float64
 6   DiabetesPedigreeFunction  768 non-null    float64
 7   Age                       768 non-null    int64  
 8   Outcome                   768 non-null    int64  
dtypes: float64(2), int64(7)
memory usage: 54.1 KB
Output dari fungsi info() menunjukkan bahwa semua kolom memiliki nilai yang lengkap dan juga tipe data dari tiap kolom adalah numerik (int64 atau float64).Selanjutnya, kita akan memisahkan antara atribut dan label pada dataframe.Untuk memisahkan kolom-kolom atribut dan kolom label pada dataframe, kita bisa menggunakan indexing dari pandas seperti di bawah:# memisahkan atribut pada dataset dan menyimpannya pada sebuah variabel
X = df[df.columns[:8]]

# memisahkan label pada dataset dan menyimpannya pada sebuah variabel
y = df['Outcome']
Jika kita lihat, nilai-nilai pada dataset memiliki skala yang berbeda. Contohnya pada kolom Glucose dan kolom DiabetesPedigreeFunction. Kita perlu mengubah nilai-nilai dari setiap atribut berada pada skala yang sama. Kita dapat mencoba menggunakan standarisasi dengan fungsi StandardScaler() dari SKLearn.from sklearn.preprocessing import StandardScaler

# standarisasi nilai-nilai dari dataset
scaler = StandardScaler()
scaler.fit(X)
X = scaler.transform(X)
Setelah atribut dan label dipisah, kita bisa memisahkan data untuk training dan testing menggunakan fungsi train_test_split().from sklearn.model_selection import train_test_split

# memisahkan data untuk training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42)
Kita kemudian membuat objek Support Vector Classifier dan menampungnya pada variabel clf. Akhirnya kita sampai pada tahapan yang kita tunggu-tunggu, kita memanggil fungsi fit untuk melatih model.from sklearn.svm import SVC

# membuat objek SVC dan memanggil fungsi fit untuk melatih model
clf = SVC()
clf.fit(X_train, y_train)
Terakhir, kita bisa melihat bagaimana akurasi prediksi dari model yang kita latih terhadap data testing.# Menampilkan skor akurasi prediksi
clf.score(X_test, y_test)
Output (clf.score(X_test, y_test)):0.7559055118110236
Selamat! Anda telah berhasil mengembangkan sebuah model Support Vector Classifier untuk mendeteksi diabetes.