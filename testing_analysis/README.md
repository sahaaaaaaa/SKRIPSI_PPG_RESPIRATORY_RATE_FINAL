# Testing and Analysis

Berisi hasil olahan dari pengujian final perangkat pada 5 subjek dan 3 kondisi (Normal, After Walking, After Running), sebanyak 15 pasangan RR.

## Berkas
- `hasil_RQ1_RQ2_RR.csv`: ringkasan Bland–Altman, korelasi Pearson, dan MAE.
- `hasil_RR_per_kondisi.csv`: rerata RR sistem/referensi dan MAE per kondisi.
- `tabel_RR_per_subjek_dan_MAE.csv`: hasil RR dan absolute error per subjek/kondisi.
- `ringkasan_waktu_komputasi.csv`: statistik waktu komputasi dari trial yang memiliki blok timing valid.
- `data_RR_per_trial.csv`: data rinci per trial.
- `hasil_pengujian_lengkap.xlsx`: workbook rekap pengujian.
- `hasil_RQ3_waktu_komputasi_per_trial.csv`: detail waktu per trial.
- `05_Analisis_Pengujian_RR.py`: script analisis log Serial Monitor.

## Ringkasan hasil

- Jumlah pasangan RR: 15.
- MAE keseluruhan: 1.498 BrPM.
- Bias Bland–Altman: 0.306 BrPM.
- LoA 95%: -3.245 hingga 3.857 BrPM.
- Korelasi Pearson: 0.714.
- Rata-rata CNN inference: 820.292 ms (11 trial timing valid).
- Rata-rata total RR processing: 878.604 ms (11 trial timing valid).

## MAE per kondisi

| Kondisi | n | MAE (BrPM) |
|---|---:|---:|
| Normal | 5 | 0.941 |
| After Walking | 5 | 1.480 |
| After Running | 5 | 2.074 |

## Catatan interpretasi

- Bland–Altman menilai selisih dan kesepakatan pengukuran sistem terhadap referensi.
- Korelasi Pearson menunjukkan hubungan linear, bukan kesepakatan dua metode.
- MAE dihitung dari seluruh 15 pasangan RR.
- Ringkasan waktu komputasi hanya menggunakan 11 trial yang memiliki data timing valid; bukan 15 trial.
- File log Serial Monitor mentah sengaja tidak disertakan.
- Hasil ini merupakan evaluasi prototipe, bukan validasi klinis.

