# Prediksi Kemacetan Koridor Arteri Bandung (HMM + Random Forest)

Kode untuk proyek AOL Artificial Intelligence (COMP6468031), Kelompok 1 LB75, BINUS University @Bandung.

Proyek ini mengenali kelas kemacetan saat ini (Lancar, Padat Merayap, Macet Total) dan memprediksi
kelas satu jam ke depan di empat koridor: Pasteur, Soekarno-Hatta, Dago, dan Setiabudi.
Model utamanya Hidden Markov Model (HMM), dengan Random Forest sebagai pembanding.

Semua data di repo ini **sintetis** dan bukan data lalu lintas resmi.

## Persiapan

```
pip install -r requirements.txt
```

Perlu Python 3.10 atau lebih baru. Bila Windows memblokir berkas scipy/sklearn
(pesan "Application Control policy"), jalankan di Google Colab.

## Urutan menjalankan

| Langkah | Perintah | Hasil |
|---|---|---|
| 1 | `python gen_data_b.py` | `data_b_sekuensial.csv` (4.216 baris) |
| 2 | `python eksperimen_b.py` | `hasil_b.json`, `model_hmm.json`, `model_rf_b.joblib` (sekitar 10 menit, karena diulang 5 seed) |
| 3 | `python biaya.py` | `hasil_biaya.json` (keputusan berbasis biaya) |
| 4 | `python analisis_kesalahan.py` | ringkasan kasus Macet Total yang terlewat |
| 5 | `python analisis_kelompok_5seed.py` | selisih akurasi antarkelompok pada lima seed (Section V paper) |
| 6 | `python cv_cuaca.py` dan `python cv_cuaca2.py` | hasil uji cuaca pada HMM (Section IX paper) |
| 7 | `python figs_b.py` | grafik berbahasa Indonesia di folder `fig/` |
| 8 | `streamlit run app.py` | prototipe aplikasi di browser |

Langkah 3, 7, dan 8 memerlukan hasil langkah 2.

Eksperimen Data A (tahap proposal):

```
cd data_a
python train.py dataset_traffic_bandung_2400.csv
```

## Hasil utama

Prediksi satu jam ke depan, dalam persen, rata-rata lima seed (2026, 11, 22, 33, 44):

| Model | Akurasi | Macro F1 | Recall Macet Total |
|---|---|---|---|
| Kelas mayoritas | 47,0 | 21,3 | 0,0 |
| Persistensi | 58,3 | 57,3 | 52,4 |
| HMM homogen | 57,2 | 53,9 | 48,8 |
| Random Forest (konteks + kecepatan) | 76,8 | 72,8 | 56,3 |
| **HMM per jam** | **77,0** | **73,2** | **57,6** |

- Target akurasi (75%) dan Macro F1 (70%) tercapai. Target recall Macet Total (85%) belum tercapai.
- Batas selisih akurasi antarkelompok (10 poin) terpenuhi pada dua dari lima seed,
  jadi model belum dapat dinyatakan adil untuk semua kelompok.

## Cara memakai aplikasi

1. Pilih koridor, jenis hari, cuaca saat ini, dan jam sekarang (07.00 sampai 21.00).
2. Isi kecepatan rata-rata yang teramati sejak pukul 06.00 (km/jam, 0 sampai 120).
3. Tekan **Prediksi**. Aplikasi menampilkan kelas saat ini dan prediksi satu jam ke depan
   dari HMM, probabilitas tiap kelas, dan pembanding Random Forest.

Aplikasi memberi peringatan bila keyakinan model di bawah 50%, atau bila keputusan berbasis biaya
memilih Macet Total sedangkan label utamanya bukan Macet Total.

## Isi berkas

| Berkas | Isi |
|---|---|
| `gen_data_b.py` | Pembangkit Data B; semua asumsi tertulis di bagian atas berkas |
| `hmm_model.py` | HMM supervised: penaksiran parameter, Forward, prediksi satu jam, Viterbi |
| `eksperimen_b.py` | Pembagian data per hari, tuning RF (GroupKFold), evaluasi, fairness, bootstrap, 5 seed |
| `biaya.py` | Keputusan berbasis matriks biaya kesalahan |
| `analisis_kesalahan.py` | Analisis prediksi Macet Total yang terlewat |
| `analisis_kelompok_5seed.py` | Uji fairness HMM per koridor, jenis hari, dan cuaca pada lima seed |
| `cv_cuaca.py` | Uji HMM dengan emisi bergantung cuaca (validasi silang per hari, hanya data latih) |
| `cv_cuaca2.py` | Uji HMM dengan faktor cuaca pada matriks transisi (validasi silang per hari, hanya data latih) |
| `figs_b.py` | Pembuat grafik |
| `app.py` | Aplikasi Streamlit |
| `data_b_sekuensial.csv` | Data B hasil `gen_data_b.py` (seed 2026) |
| `data_a/` | Dataset dan skrip Random Forest tahap proposal |
| `requirements.txt` | Daftar pustaka Python |

## Batasan

Model dilatih pada data sintetis dengan asumsi tim, hanya mencakup empat koridor arteri pada
jam 06.00 sampai 22.00, tidak membedakan arah, dan bukan alat navigasi. Hasilnya tidak
menunjukkan kinerja pada lalu lintas Bandung yang sebenarnya.

## Tim

| Nama | Tanggung jawab utama |
|---|---|
| Michael Alinskie (Koordinator) | Perancangan dan evaluasi model, formulasi matematis, tuning, kompilasi laporan |
| Frizzi Adi Cristhopher | Pipeline data dan prapemrosesan, pengembangan prototipe, visualisasi hasil |
| Grace Elisabeth | Analisis etika, fairness, dan safety; studi literatur |

Dosen mata kuliah: Ms. Selvi Lukman

## Penggunaan AI

Tim memakai Claude sebagai asisten AI generatif, antara lain untuk menulis dan memperbaiki kode.
Rinciannya ada di paper dan formulir deklarasi penggunaan AI.
