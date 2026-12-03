# Feature Extraction Experiment

Folder ini memuat:
- `Lampiran_Tabel_Hasil_Ekstraksi_65_Fitur_S01_Normal_Trial1.xlsx`: tabel hasil eksperimen ekstraksi 65 fitur untuk S01, kondisi normal, trial 1.
- `generate_65_features_table.py`: script Python untuk mengekstraksi 65 fitur dari satu window PPG yang sudah dipreproses dan menyimpan hasilnya ke Excel.

## Metode ekstraksi
- Window: 20 detik (1000 sampel pada 50 Hz).
- DWT: Daubechies 2 (db2), level 4.
- Koefisien: A4, D4, D3, D2, D1.
- Setiap koefisien menghasilkan 13 fitur statistik, sehingga total 5 × 13 = 65 fitur.

## Cara menjalankan

Install dependensi:

```bash
pip install numpy pandas PyWavelets openpyxl
```

Siapkan CSV satu window yang sudah melalui preprocessing dan memiliki kolom `ppg`, kemudian jalankan:

```bash
python generate_65_features_table.py --input window_ppg.csv --column ppg --output hasil_65_fitur.xlsx
```

Script ini hanya menjalankan tahap DWT dan ekstraksi fitur. Script tidak melakukan resampling, normalisasi, atau filtering; input harus sudah berupa window hasil preprocessing. Untuk input selain 1000 sampel, sesuaikan `--expected-samples` hanya jika memang sesuai dengan rancangan eksperimen.

**Catatan:** file Excel adalah hasil eksperimen yang telah disimpan. Script generator adalah implementasi yang dapat digunakan kembali untuk menghasilkan tabel fitur dari input window; bukan klaim bahwa script tersebut merupakan file sumber historis yang persis sama dengan pembuat Excel lampiran.
