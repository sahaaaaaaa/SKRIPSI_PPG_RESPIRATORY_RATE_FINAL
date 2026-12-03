# PPG-Based Respiratory Rate Estimation Using Feature-Based 1D CNN

Repository ini berisi implementasi sistem estimasi laju pernapasan (*Respiratory Rate/RR*) berbasis sinyal *Photoplethysmogram* (PPG) menggunakan model *feature-based 1D CNN*.

## Perangkat keras
- ESP32-S3 N16R8
- Sensor PPG MAX30102
- OLED SSD1306

## Alur sistem
1. Akuisisi sinyal PPG.
2. Preprocessing dan Butterworth band-pass filtering.
3. Ekstraksi 65 fitur statistik menggunakan DWT.
4. Estimasi RR menggunakan model 1D CNN.
5. Implementasi model melalui TensorFlow Lite Micro pada ESP32-S3.

## Struktur repository
- `01_Olah_Dataset_Capno.py`: preprocessing dan ekstraksi fitur dataset CapnoBase.
- `02_Olah_Dataset_BIDMC.py`: preprocessing dan ekstraksi fitur dataset BIDMC.
- `03_Train_1DCNN.py`: pelatihan dan evaluasi model.
- `04_convert_tflite.py`: konversi model ke TensorFlow Lite.
- `firmware/RESPITORY-RATE_50HZ.ino`: firmware ESP32-S3.
- `firmware/model_data.h`: data model untuk firmware.
- `feature_extraction_experiment/`: dokumentasi eksperimen ekstraksi fitur.
- `testing_analysis/`: tempat hasil olahan pengujian.

## Catatan
Script pelatihan menggunakan konfigurasi direktori lokal Windows yang perlu disesuaikan sebelum dijalankan. Dataset CapnoBase dan BIDMC tidak disertakan; pengguna harus memperoleh dataset sesuai ketentuan sumbernya. Log Serial Monitor mentah tidak disertakan.

Repositori ini merupakan dokumentasi prototipe akademik dan bukan pengganti alat pemantauan klinis tersertifikasi.
