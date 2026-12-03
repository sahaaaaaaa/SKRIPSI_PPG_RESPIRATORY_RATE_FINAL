# Analisis Hasil Pengujian RR Perangkat

## 1. Data Pengujian

Pengujian dilakukan terhadap 5 subjek dengan 3 kondisi pengukuran, yaitu Normal, After Walking, dan After Running. Dengan demikian, diperoleh 15 pasangan data yang terdiri atas hasil estimasi RR dari sistem dan nilai RR referensi.

Dari 15 pengujian tersebut, hanya 11 pengujian yang memiliki informasi waktu komputasi valid. Oleh karena itu, analisis waktu komputasi hanya menggunakan 11 data tersebut, sedangkan analisis akurasi menggunakan seluruh 15 pasangan data.

## 2. Akurasi dan Kesesuaian Hasil Pengukuran

Hasil evaluasi menunjukkan nilai Mean Absolute Error (MAE) sebesar 1,498 BrPM dari 15 pasangan pengukuran. Nilai tersebut menunjukkan rata-rata selisih absolut antara hasil estimasi sistem dan nilai RR referensi.

Analisis Bland–Altman menghasilkan nilai bias sebesar 0,306 BrPM dengan batas kesepakatan 95% (*Limits of Agreement*/LoA) sebesar -3,245 hingga 3,857 BrPM. Bias positif menunjukkan bahwa hasil estimasi sistem cenderung sedikit lebih tinggi dibandingkan nilai referensi.

Nilai korelasi Pearson sebesar 0,714 menunjukkan adanya hubungan linear positif antara hasil estimasi sistem dan nilai RR referensi. Namun, korelasi tidak secara langsung menunjukkan tingkat kesepakatan antara kedua metode pengukuran.

## 3. Analisis MAE Berdasarkan Kondisi Pengujian

Hasil perhitungan MAE pada masing-masing kondisi adalah sebagai berikut:

- **Normal:** 0,941 BrPM (n = 5).
- **After Walking:** 1,480 BrPM (n = 5).
- **After Running:** 2,074 BrPM (n = 5).

Berdasarkan hasil tersebut, kondisi Normal menghasilkan nilai MAE terendah, sedangkan kondisi After Running menghasilkan nilai MAE tertinggi. Hal ini menunjukkan bahwa pada pengujian yang dilakukan, kesalahan estimasi cenderung lebih besar setelah subjek melakukan aktivitas fisik yang lebih intens.

Meskipun demikian, hasil tersebut merupakan gambaran deskriptif dari pengujian terhadap lima subjek pada setiap kondisi sehingga belum dapat digeneralisasikan sebagai tingkat performa klinis sistem.

## 4. Analisis Waktu Komputasi

Berdasarkan 11 pengujian yang memiliki data waktu komputasi valid, diperoleh hasil sebagai berikut:

- Rata-rata waktu inferensi CNN sebesar 820,292 ms.
- Rata-rata total waktu pemrosesan RR sebesar 878,604 ms.
- Rata-rata waktu DWT dan ekstraksi fitur sebesar 20,280 ms.
- Rata-rata waktu Butterworth filtering sebesar 16,086 ms.

Waktu inferensi CNN merupakan waktu yang dibutuhkan model untuk menghasilkan estimasi RR berdasarkan fitur masukan. Sementara itu, total waktu pemrosesan RR mencakup tahapan pemrosesan sebelum dan selama inferensi model, sesuai pencatatan waktu pada firmware.

Hasil tersebut menunjukkan bahwa proses inferensi CNN merupakan bagian dengan waktu komputasi terbesar dibandingkan tahapan pemrosesan lainnya.

## 5. Batasan Interpretasi Hasil

Analisis Bland–Altman digunakan untuk mengevaluasi kesesuaian hasil pengukuran sistem terhadap nilai referensi, sedangkan korelasi Pearson digunakan untuk mengetahui hubungan linear antara keduanya.

Jumlah data pengujian yang terbatas, yaitu 15 pasangan pengukuran, menyebabkan hasil evaluasi ini masih terbatas pada pengujian prototipe dan belum dapat digunakan sebagai dasar untuk menyatakan validitas klinis perangkat.
