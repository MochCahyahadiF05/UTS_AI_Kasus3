# UTS Intelegensi Buatan — Klasifikasi Spesies Penguin

**Nama:** Mochammad Cahyahadi Fadhlurrahman  
**NIM:** 23552011347  
**Kelas:** TIF RP 23D

## Struktur folder

```text
UTS_AI_Kasus3/
├── dataset/
│   └── kasus03_penguins.csv    # 344 pengamatan, 8 kolom
├── models/
│   └── penguin.joblib          # Pipeline terlatih, kelas, dan hasil evaluasi
├── notebook/
│   └── kasus03_colab.ipynb  # Pelatihan dan demo Streamlit di Colab
├── app.py                     # Formulir prediksi dan tab evaluasi
├── fitur.py                   # Pemeriksaan ukuran fisik dan perhitungan rasio paruh
├── latih.py                   # Pembagian data, validasi, evaluasi, dan penyimpanan model
├── Lapora_IntelegensiBuatan_23552011347_MochammadCahyahadiFadhlurahman.pdf
└── README.md
```

## Laporan

### 1. Temuan Feature Engineering

Dataset `kasus03_penguins.csv` memuat 344 pengamatan dengan delapan kolom. Kolom target `species` terdiri atas 152 Adelie, 68 Chinstrap, dan 124 Gentoo. Audit menemukan 0 baris duplikat dan seluruh label spesies terisi. Semua ukuran fisik yang tercatat bernilai positif dan berhingga.

Panjang paruh, kedalaman paruh, panjang sirip, dan massa tubuh masing-masing memiliki dua nilai kosong. Median digunakan untuk mengisi nilai numerik karena relatif tahan terhadap nilai ekstrem. Kolom jenis kelamin (`sex`) memiliki 11 nilai kosong. Pengisian dengan modus mempertahankan pengamatan tersebut, meskipun kategori pengganti belum tentu sama dengan jenis kelamin sebenarnya.

Fitur `rasio_paruh` dihitung dengan membagi panjang paruh dengan kedalamannya. Pada pengamatan pertama, 39,1 mm dibagi 18,7 mm menghasilkan rasio 2,09. Rasio menggambarkan bentuk paruh, sedangkan kedua ukuran asli dipertahankan karena paruh berukuran berbeda dapat memiliki rasio yang sama. Kolom `year` dikeluarkan karena mencatat tahun survei 2007–2009 dan model ditujukan untuk pengamatan baru tanpa masukan tahun.

### 2. Perbandingan Model

Data dibagi secara terstratifikasi menjadi 275 pengamatan latih dan 69 pengamatan uji. Logistic Regression dan K-Nearest Neighbors (KNN) dibandingkan pada lima lipatan data latih yang sama. Pada setiap putaran, pipeline mempelajari imputasi, standardisasi, dan encoding hanya dari bagian pelatihan. F1-macro dipilih agar ketiga spesies mendapat bobot yang sama.

| Algoritma | Rata-rata F1-macro validasi |
|---|---:|
| Logistic Regression | 0,9921 |
| KNN (k = 5) | **0,9969** |

KNN memperoleh rata-rata F1-macro tertinggi. Model ini dilatih kembali pada seluruh data latih, kemudian dievaluasi satu kali pada data uji.

### 3. Hasil Metrik

Pada 69 pengamatan uji, KNN menghasilkan **68 prediksi benar**. Akurasi mencapai **98,55%** (68/69) dan F1-macro sebesar **0,9829**. Tabel berikut merinci hasil pada setiap spesies.

| Spesies | Jumlah uji | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Adelie | 30 | 1,0000 | 0,9667 | 0,9831 |
| Chinstrap | 14 | 0,9333 | 1,0000 | 0,9655 |
| Gentoo | 25 | 1,0000 | 1,0000 | 1,0000 |

**Matriks kebingungan.** Baris menunjukkan spesies sebenarnya dan kolom menunjukkan hasil prediksi.

| Spesies aktual | Prediksi Adelie | Prediksi Chinstrap | Prediksi Gentoo |
|---|---:|---:|---:|
| Adelie | 29 | 1 | 0 |
| Chinstrap | 0 | 14 | 0 |
| Gentoo | 0 | 0 | 25 |

## 4. Interpretasi

Satu penguin Adelie diprediksi sebagai Chinstrap. Akibatnya, model mengenali 29 dari 30 Adelie sehingga recall Adelie sebesar 0,9667. Semua 14 Chinstrap berhasil dikenali, tetapi satu Adelie ikut masuk dalam 15 prediksi Chinstrap. Hal ini menurunkan precision Chinstrap menjadi 14/15 atau 0,9333 dan menjelaskan mengapa F1-score Chinstrap paling rendah.

Seluruh 25 Gentoo pada data uji dikenali dengan benar. F1-macro sebesar 0,9829 merangkum kinerja ketiga spesies dengan merata-ratakan F1-score masing-masing. Nilai ini menggambarkan kinerja pada pembagian data uji tersebut. Untuk Chinstrap, kesimpulan perlu mempertimbangkan jumlah sampel ujinya yang hanya 14.