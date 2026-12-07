# Klasifikasi Gambar Kucing vs Anjing dengan CNN dan Transfer Learning

Halo, saya **Raihan Putra Nurhamsyah**, mahasiswa Teknik Informatika Universitas Pamulang. Selamat datang di repositori tugas praktikum deep learning saya! 👋

Di repositori ini saya membangun model yang bisa **membedakan foto kucing dan foto anjing**. Awalnya saya mengikuti latihan di modul TensorFlow dosen saya, yaitu mengklasifikasi foto kamar yang rapi atau berantakan. Lalu dosen meminta datasetnya diganti menjadi gambar kucing dan anjing. Saya mengerjakan semuanya dari nol sampai model jadi: mengambil data, mengenali data, augmentasi gambar, membangun dan melatih model, mengevaluasi, sampai mengujinya dengan foto saya sendiri.

README ini saya tulis supaya siapa pun yang membuka repositori ini, bahkan yang belum pernah belajar deep learning, bisa paham **apa yang saya kerjakan dan kenapa setiap langkahnya perlu dilakukan**. Termasuk bagian yang tidak berjalan mulus, karena dari situ saya belajar paling banyak.

---

## Sebenarnya, ini proyek tentang apa?

Bagi manusia, membedakan kucing dan anjing hampir tanpa berpikir. Bagi komputer, sebuah foto hanyalah tumpukan angka (nilai piksel). Pertanyaannya: **bisakah komputer belajar sendiri pola apa yang membedakan keduanya, hanya dari contoh-contoh gambar yang sudah diberi label?**

Karena yang diprediksi adalah kategori (kucing atau anjing), jenis masalahnya adalah **klasifikasi biner** pada *supervised learning*. Untuk gambar, algoritma yang paling umum dipakai adalah **Convolutional Neural Network (CNN)**, jaringan saraf tiruan yang memang dirancang untuk membaca pola visual seperti tepi, tekstur, bentuk telinga, dan bentuk moncong.

## Dataset yang dipakai

Saya memakai dataset **Cats and Dogs** dari Kaggle ([marquis03/cats-and-dogs](https://www.kaggle.com/datasets/marquis03/cats-and-dogs)). Data diunduh otomatis lewat `kagglehub`, jadi tidak perlu mengunduh manual. Setiap kelas disimpan di folder sendiri, dan nama folder itulah yang dipakai sebagai label.

| Bagian | Kucing (`cat`) | Anjing (`dog`) | Total |
|---|---|---|---|
| Data latih (`train`) | 95 | 180 | 275 |
| Data validasi (`val`) | 24 | 46 | 70 |

Ada dua hal penting yang langsung terlihat dari tabel ini:

1. **Datasetnya kecil.** Hanya 275 gambar latih. Untuk ukuran deep learning, ini sangat sedikit.
2. **Datasetnya tidak seimbang.** Anjing hampir dua kali lebih banyak dari kucing (sekitar 65% data adalah anjing). Hal ini ternyata berdampak besar pada hasil, dan saya ceritakan di bagian evaluasi.

---

## Perjalanan saya, tahap demi tahap

Berikut urutan yang saya kerjakan di notebook. Di setiap tahap saya jelaskan **apa yang dilakukan** dan **kenapa harus dilakukan**.

### 1. Cek lingkungan kerja
Saya memastikan versi TensorFlow yang dipakai adalah 2.x ke atas dan mengecek apakah GPU tersedia.

**Kenapa begitu?** Kode di modul memakai API TensorFlow 2. Selain itu, melatih jaringan saraf pada gambar jauh lebih cepat dengan GPU. Pada percobaan saya di Google Colab tanpa GPU, satu epoch memakan sekitar 10 sampai 20 detik, masih wajar karena datanya kecil.

### 2. Mengunduh dataset dan memahami struktur folder
Dataset diunduh dengan `kagglehub`, lalu saya menelusuri foldernya secara otomatis untuk mencari folder `train` dan `val`.

**Kenapa begitu?** Struktur folder dataset dari Kaggle bisa berbeda dari yang dibayangkan. Misalnya, nama folder kelasnya ternyata `cat` dan `dog` (bukan `cats` dan `dogs`), dan di dalam folder latih ada file `classname.txt` yang bukan gambar dan bukan folder. Kalau struktur ini tidak diperiksa dulu, kode pembaca data bisa error atau salah membaca label.

### 3. Eksplorasi data
Saya menghitung jumlah gambar tiap kelas dan menampilkan beberapa contoh gambar secara acak.

**Kenapa penting?** Dari sinilah saya tahu datasetnya kecil dan tidak seimbang. Pengetahuan ini menentukan keputusan-keputusan berikutnya (augmentasi, bobot kelas, dan cara membaca hasil).

### 4. Pre-processing dengan image augmentation
Dengan `ImageDataGenerator`, semua nilai piksel dinormalisasi ke rentang 0 sampai 1 (`rescale=1./255`). Khusus data latih, gambar juga diaugmentasi secara acak: diputar sampai 20°, digeser, di-*zoom*, di-*shear*, dan dibalik horizontal. Data validasi hanya dinormalisasi.

**Kenapa begitu?** Dengan hanya 275 gambar, model gampang *overfitting* (menghafal gambar latih). Augmentasi membuat model melihat variasi baru di setiap epoch, seolah-olah datanya lebih banyak. Augmentasi **tidak** diterapkan pada data validasi, karena data validasi harus mewakili gambar apa adanya agar penilaiannya jujur.

### 5. Menyiapkan data latih dan validasi
Dengan `flow_from_directory`, semua gambar diubah ukurannya menjadi **160×160 piksel** dan dibaca per *batch* berisi 32 gambar. Label ditentukan otomatis dari nama folder, urut abjad: **`cat` = 0 dan `dog` = 1**. Pada data validasi, pengacakan dimatikan (`shuffle=False`).

**Kenapa begitu?** Jaringan saraf butuh input berukuran seragam. Ukuran 160×160 saya pilih karena didukung langsung oleh bobot pretrained MobileNetV2 yang dipakai di tahap 10. Pengacakan data validasi dimatikan agar urutan prediksi sama dengan urutan label ketika membuat confusion matrix.

Di tahap ini juga saya menghitung **class weight**: kelas kucing yang lebih sedikit diberi bobot lebih besar saat pelatihan, sehingga kesalahan pada kucing "dihukum" lebih berat dan model tidak mengabaikannya.

### 6. Membangun arsitektur CNN
Model terdiri dari empat blok **Convolution → BatchNormalization → MaxPooling**, lalu `GlobalAveragePooling2D`, `Dropout`, dan dua `Dense` layer. Layer terakhir hanya satu neuron dengan aktivasi `sigmoid`.

**Kenapa begitu?**

- **Convolution** adalah "kaca pembesar" yang menyapu gambar untuk mencari pola. Blok awal menangkap pola sederhana (garis, tepi), blok yang lebih dalam menangkap pola yang lebih rumit (bentuk telinga, mata, moncong).
- **MaxPooling** memperkecil ukuran gambar sambil mempertahankan informasi terpenting, sehingga pelatihan lebih cepat.
- **BatchNormalization** menjaga pelatihan lebih stabil.
- **GlobalAveragePooling2D** menggantikan `Flatten` supaya jumlah parameter jauh lebih sedikit, cocok untuk data kecil.
- **Dropout** mematikan sebagian neuron secara acak saat latihan agar model tidak bergantung pada neuron tertentu.
- **Sigmoid** menghasilkan angka antara 0 dan 1: makin dekat ke 1 berarti makin yakin gambar itu **anjing**, makin dekat ke 0 berarti makin yakin **kucing**.

### 7. Compile dan melatih model
Fungsi loss yang dipakai adalah `binary_crossentropy` dan optimizer `Adam`. Saya menambahkan dua *callback*: `EarlyStopping` (berhenti kalau `val_loss` tidak membaik, lalu mengembalikan bobot terbaik) dan `ModelCheckpoint` (menyimpan model terbaik ke `model_cnn_terbaik.keras`).

**Kenapa begitu?** `binary_crossentropy` adalah ukuran kesalahan yang standar untuk dua kelas, dengan rumus

$$L = -\frac{1}{n}\sum \left[ y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i) \right]$$

Artinya, model dihukum berat bila yakin pada jawaban yang salah. `Adam` dipilih karena efisien dan umum dipakai. `EarlyStopping` mencegah latihan berlebihan yang justru membuat model overfitting.

### 8. Evaluasi model
Model dinilai pada data validasi dengan grafik akurasi dan loss, *confusion matrix*, dan *classification report* (precision, recall, F1).

**Kenapa tidak cukup dengan akurasi saja?** Pelajaran terbesar dari proyek ini ada di sini. Kalau 65% data adalah anjing, model yang **selalu menebak "anjing"** sudah otomatis mendapat akurasi sekitar 65%, padahal ia tidak mengenali kucing sama sekali. Itu sebabnya saya juga melihat **recall** tiap kelas:

$$\text{Precision} = \frac{TP}{TP+FP} \qquad \text{Recall} = \frac{TP}{TP+FN} \qquad F1 = 2\cdot\frac{\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}$$

Recall menjawab pertanyaan: *dari semua kucing yang sebenarnya ada, berapa persen yang berhasil ditemukan model?*

### 9. Pengujian dengan gambar baru
Saya menampilkan prediksi pada 8 gambar acak dari data validasi (judul hijau = benar, merah = salah), lalu menguji **foto kucing milik saya sendiri** lewat fitur upload di Colab. Hasil kedua model ditampilkan berdampingan.

**Kenapa penting?** Angka di tabel tidak sama dengan rasa percaya terhadap model. Menguji dengan foto di luar dataset adalah cara paling jujur untuk melihat apakah model benar-benar bisa dipakai.

### 10. Model akhir: Transfer Learning dengan MobileNetV2
Karena datanya kecil, saya memakai **MobileNetV2** yang sudah dilatih pada jutaan gambar ImageNet sebagai pengekstraksi fitur. Bobotnya saya bekukan, lalu hanya lapisan klasifikasi di atasnya (`GlobalAveragePooling2D → Dropout → Dense(sigmoid)`) yang dilatih. Karena MobileNetV2 mengharapkan input berrentang -1 sampai 1, saya menambahkan layer `Rescaling` di dalam model.

**Kenapa begitu?** Ibarat orang yang sudah terbiasa mengenali ribuan benda, ia tidak perlu belajar dari nol untuk membedakan kucing dan anjing, cukup belajar sedikit penyesuaian. Pada dataset sekecil ini, pendekatan tersebut jauh lebih masuk akal daripada melatih CNN dari nol.

---

## Hasil yang saya dapatkan

### Percobaan pertama

Pada percobaan pertama (CNN tanpa `class_weight`, gambar 150×150), hasil pada 70 data validasi adalah sebagai berikut.

| Model | Akurasi validasi | Recall kucing | Recall anjing | F1 kucing | F1 anjing |
|---|---|---|---|---|---|
| CNN dari nol | 0,657 | **0,00** | 1,00 | 0,00 | 0,79 |
| **MobileNetV2 (transfer learning)** | **0,943** | **0,88** | 0,98 | 0,91 | 0,96 |

**Cara membacanya:**

- **CNN dari nol gagal belajar.** Akurasi latih 0,6545 dan akurasi validasinya 0,6571 persis sama dengan proporsi anjing di datanya (180 dari 275, dan 46 dari 70). Recall kucingnya 0%. Artinya model **menebak "anjing" untuk semua gambar**. Akurasi 65% di sini bukan kemampuan, melainkan kebetulan dari komposisi data.
- **MobileNetV2 jauh lebih baik.** Dari 70 gambar validasi, 66 ditebak benar: 21 dari 24 kucing dan 45 dari 46 anjing. Akurasi latih dan validasinya berdekatan, jadi tidak ada tanda overfitting yang parah.
- **Uji foto sendiri.** Saya mengunggah foto kucing saya ke model CNN, dan hasilnya "dogs" dengan keyakinan 60,5%. Ini konsisten dengan temuan di atas: model memang selalu condong ke anjing.

### Setelah perbaikan

Dari percobaan pertama saya melakukan perbaikan: `class_weight`, `BatchNormalization` dan `GlobalAveragePooling2D` pada CNN, learning rate yang lebih kecil (0,0003), `EarlyStopping` yang lebih sabar, dan ukuran gambar 160×160. Hasil setelah perbaikan:

| Model | Akurasi validasi | Recall kucing | Recall anjing | F1 kucing | F1 anjing |
|---|---|---|---|---|---|
| CNN dari nol | … | … | … | … | … |
| **MobileNetV2 (transfer learning)** | … | … | … | … | … |

<!-- TODO: isi tabel di atas dengan hasil Run all notebook versi terbaru, lalu hapus komentar ini. -->

---

## Kenapa CNN dan MobileNetV2 yang dipilih?

**CNN dipilih karena cocok untuk gambar.** Berbeda dengan jaringan saraf biasa (MLP) yang memperlakukan setiap piksel secara terpisah, CNN memakai filter yang menyapu seluruh gambar, sehingga pola seperti tepi dan bentuk bisa dikenali di mana pun letaknya. Inilah alasan CNN menjadi pendekatan standar klasifikasi gambar [3].

**MobileNetV2 dipilih sebagai model akhir karena datanya kecil.** MobileNetV2 [1] adalah arsitektur yang dirancang ringan sehingga cepat dan hemat memori, dan bobot pretrained-nya berasal dari pelatihan pada dataset ImageNet [2]. Konsep memindahkan pengetahuan dari satu tugas ke tugas lain disebut *transfer learning* [4]. Hasil percobaan saya sejalan dengan alasan ini: pada data sekecil ini, CNN dari nol kesulitan sedangkan transfer learning langsung mencapai akurasi di atas 90%.

**Augmentasi dipakai** karena teknik ini umum dipakai untuk mengurangi overfitting pada dataset gambar yang terbatas [5].

CNN dari nol tetap saya pertahankan sebagai **pembanding (*baseline*)**. Dengan begitu terlihat seberapa besar manfaat transfer learning, dan terlihat pula apa yang terjadi bila model dilatih dari nol pada data yang sedikit dan timpang.

---

## Kesimpulan

Pada dataset kucing dan anjing yang kecil dan tidak seimbang ini, **MobileNetV2 dengan transfer learning adalah model terbaik** (akurasi validasi sekitar 94% pada percobaan pertama), sedangkan CNN dari nol sulit belajar dan cenderung menebak kelas mayoritas. Pelajaran terpentingnya: **akurasi saja bisa menipu**. Sebelum percaya pada sebuah model, lihat komposisi datanya dan periksa recall tiap kelasnya. Model dengan akurasi 65% bisa saja tidak mengenali satu kelas pun sama sekali.

---

## Isi repositori

```
.
├── klasifikasi_kucing_vs_anjing_cnn_v2.ipynb   # notebook utama (kode + penjelasan tiap langkah)
├── README.md                                   # dokumen ini
└── (hasil setelah notebook dijalankan)
    └── model_cnn_terbaik.keras                 # bobot terbaik model CNN dari callback ModelCheckpoint
```

Dataset tidak disertakan di repositori karena diunduh otomatis saat notebook dijalankan.

## Cara menjalankan

**Opsi 1: Google Colab (paling mudah).** Unggah file `klasifikasi_kucing_vs_anjing_cnn_v2.ipynb` ke [Google Colab](https://colab.research.google.com), lalu pilih *Runtime → Run all*. Dataset akan diunduh otomatis. Untuk pelatihan yang lebih cepat, pilih *Runtime → Change runtime type → GPU*. Pada bagian pengujian, Colab akan meminta Anda mengunggah foto kucing atau anjing.

**Opsi 2: di komputer sendiri.**

```bash
# 1. Salin repositori
git clone <URL-REPOSITORI-INI>
cd <NAMA-FOLDER>

# 2. Pasang pustaka yang dibutuhkan
pip install tensorflow kagglehub scikit-learn pandas numpy matplotlib jupyter

# 3. Buka notebook
jupyter notebook klasifikasi_kucing_vs_anjing_cnn_v2.ipynb
```

Catatan: sel unggah foto memakai `google.colab`, sehingga hanya berjalan di Colab. Di komputer sendiri, gunakan fungsi `prediksi_gambar(model, path)` dengan path foto Anda.

## Teknologi yang dipakai

Python, TensorFlow/Keras, kagglehub, scikit-learn, pandas, NumPy, dan Matplotlib.

## Catatan dan rencana pengembangan

Saya menulis ini apa adanya supaya jujur soal batasannya:

- **Data validasinya hanya 70 gambar**, jadi satu gambar saja setara sekitar 1,4% akurasi. Selisih kecil antarpercobaan jangan dianggap pasti.
- **Tidak ada data uji terpisah.** Data validasi dipakai untuk memantau latihan (`EarlyStopping`, `ModelCheckpoint`) sekaligus untuk menilai akhir, sehingga hasilnya bisa sedikit lebih optimis daripada kenyataan. Idealnya ada data uji tersendiri yang tidak disentuh saat latihan.
- **Hasil bisa berbeda tiap kali dijalankan.** Augmentasi dan inisialisasi bobot bersifat acak dan saya belum mengunci *random seed*.
- **CNN dari nol kemungkinan tetap kalah** dari transfer learning pada data sekecil ini. Menambah data akan membantu lebih banyak daripada mengutak-atik arsitektur.
- **MobileNetV2 masih dibekukan sepenuhnya.** Ke depan saya ingin mencoba *fine-tuning* (membuka beberapa layer terakhir dengan learning rate sangat kecil) dan *cross validation*.
- `ImageDataGenerator` sudah ditandai usang di versi Keras terbaru. Ke depan bisa diganti dengan `image_dataset_from_directory` dan layer augmentasi Keras.
- Foto yang diuji hanya foto kucing/anjing biasa. Model belum pernah diuji pada gambar yang mengandung keduanya, hewan lain, atau gambar tanpa hewan.

## Referensi

1. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4510-4520. https://arxiv.org/abs/1801.04381
2. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A Large-Scale Hierarchical Image Database. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 248-255.
3. LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep Learning. *Nature*, 521, 436-444.
4. Pan, S. J., & Yang, Q. (2010). A Survey on Transfer Learning. *IEEE Transactions on Knowledge and Data Engineering*, 22(10), 1345-1359.
5. Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on Image Data Augmentation for Deep Learning. *Journal of Big Data*, 6, 60.

## Sumber data dan acuan

- Dataset: *Cats and Dogs*, Kaggle, oleh marquis03: <https://www.kaggle.com/datasets/marquis03/cats-and-dogs>
- Notebook acuan: *Cats vs Dogs Image Classification using CNN and Transfer Learning*, Kaggle, oleh arafayansari: <https://www.kaggle.com/code/arafayansari/cats-vs-dogs-image-classification-using-cnn-and-tr/notebook>
- Alur latihan mengikuti modul TensorFlow dari dosen (klasifikasi kamar rapi vs berantakan), dengan dataset diganti.

---

Terima kasih sudah mampir dan membaca sampai akhir! Kalau ada saran atau masukan, silakan buka *issue* di repositori ini. 🙌

**Raihan Putra Nurhamsyah**
Teknik Informatika, Universitas Pamulang
