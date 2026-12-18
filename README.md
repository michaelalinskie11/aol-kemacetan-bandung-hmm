# Prediksi Kemacetan Koridor Arteri Bandung (HMM + Random Forest)

Kode untuk laporan AOL Artificial Intelligence (COMP6468031), Kelompok 1 LB75.
Semua data di folder ini **sintetis** dan bukan data lalu lintas resmi.

## Persiapan

```
pip install -r requirements.txt
```

Python 3.10 atau lebih baru. Bila Windows memblokir berkas scipy/sklearn
(pesan "Application Control policy"), jalankan di Google Colab.

## Urutan menjalankan

| Langkah | Perintah | Hasil |
|---|---|---|
| 1 | `python gen_data_b.py` | `data_b_sekuensial.csv` (4.216 baris) |
| 2 | `python eksperimen_b.py` | `hasil_b.json`, `model_hmm.json`, `model_rf_b.joblib` (sekitar 10 menit, karena diulang 5 seed) |
| 3 | `python biaya.py` | `hasil_biaya.json` (keputusan berbasis biaya) |
| 4 | `python analisis_kesalahan.py` | ringkasan kasus Macet Total yang terlewat |
| 5 | `python figs_b.py` | grafik di folder `fig/` (buat folder `fig` dulu bila belum ada) |
| 6 | `streamlit run app.py` | aplikasi MVP di browser |
| 7 | `python cv_cuaca.py` dan `python cv_cuaca2.py` | hasil uji cuaca pada HMM (Bagian IX paper) |

Eksperimen Data A (tahap proposal): `cd data_a` lalu `python train.py dataset_traffic_bandung_2400.csv`.

## Cara memakai aplikasi

1. Pilih koridor, jenis hari, cuaca saat ini, dan jam sekarang (07.00 sampai 21.00).
2. Isi kecepatan rata-rata yang teramati sejak pukul 06.00 (km/jam, 0 sampai 120).
3. Tekan **Prediksi**. Aplikasi menampilkan kelas saat ini dan prediksi satu jam ke depan
   dari HMM, probabilitas tiap kelas, pembanding Random Forest, dan peringatan bila
   keyakinan model di bawah 50% atau peluang Macet Total cukup besar.

## Isi berkas

| Berkas | Isi |
|---|---|
| `gen_data_b.py` | Pembangkit Data B; semua asumsi tertulis di bagian atas berkas |
| `hmm_model.py` | HMM supervised: penaksiran parameter, Forward, prediksi 1 jam, Viterbi |
| `eksperimen_b.py` | Pembagian data per hari, tuning RF (GroupKFold), evaluasi, fairness, bootstrap, 5 seed |
| `biaya.py` | Keputusan berbasis matriks biaya kesalahan |
| `analisis_kesalahan.py` | Analisis prediksi Macet Total yang terlewat |
| `cv_cuaca.py` | Uji HMM dengan emisi bergantung cuaca (validasi silang per hari, hanya data latih) |
| `cv_cuaca2.py` | Uji HMM dengan faktor cuaca pada matriks transisi (validasi silang per hari, hanya data latih) |
| `figs_b.py` | Grafik laporan |
| `app.py` | Aplikasi Streamlit |
| `data_b_sekuensial.csv` | Data B hasil `gen_data_b.py` (seed 2026) |
| `data_a/` | Dataset dan skrip Random Forest tahap proposal |

## Batasan

Model dilatih pada data sintetis dengan asumsi tim, hanya mencakup 4 koridor arteri pada
jam 06.00 sampai 22.00, tidak membedakan arah, dan bukan alat navigasi.
