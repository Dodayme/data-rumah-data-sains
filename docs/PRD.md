# PRD: Website Segmentasi dan Prediksi Harga Rumah

*Product Requirements Document untuk implementasi Project Data Sains, dibuat untuk dikerjakan dengan AI agent Codex. Bahasa antarmuka: Indonesia.*

## 1. Ringkasan

Website berbasis **Streamlit (Python)** yang mengimplementasikan hasil Laporan Project Data Sains BAB 1-7: segmentasi rumah dengan **K-Means** dan prediksi harga dengan **Regresi Linear**, memakai dataset *Daftar Harga Rumah (Jakarta Selatan, dominan Tebet)* dari Kaggle.

Website memiliki empat fitur utama:

1. Prediksi harga dari input LB, LT, KT, KM, GRS.
2. Penentuan segmen/cluster rumah dari input.
3. Dashboard EDA (distribusi, korelasi, grafik).
4. Halaman evaluasi model (R², MAE, RMSE, Silhouette, galat per segmen).

**Prinsip utama untuk Codex:** website harus **mereproduksi angka laporan**, bukan menghasilkan angka baru. Semua angka acuan ada di Bagian 8 dan harus lolos sebagai uji otomatis. Jangan mengubah parameter model, fitur, atau keputusan cleaning yang tidak tertulis di dokumen ini. Bila ada hal yang tidak jelas, **berhenti dan tanyakan**, jangan mengarang.

## 2. Sumber Kebenaran (File Masukan)

| File | Isi | Peran |
| --- | --- | --- |
| `DATA_RUMAH.xlsx` | 1.010 baris, kolom NO, NAMA RUMAH, HARGA, LB, LT, KT, KM, GRS (Sheet1) | **Sumber data utama** |
| `Data_Rumah_Cleaning_1010.xlsx` | Sheet Data berisi flag duplikat/outlier (sheet: Petunjuk, Ringkasan, Data) | Referensi saja. Kolom KEPUTUSAN masih kosong, jangan dipakai sebagai sumber data akhir |
| `Data_Rumah_C_Tanpa_Outlier.xlsx` | 869 baris (skenario C) | **Tidak dipakai** (di luar lingkup) |
| `Laporan_Project_Data_Sains_BAB1-7.docx` | Laporan lengkap | Sumber spesifikasi metode dan angka acuan |

Dataset asli: https://www.kaggle.com/datasets/wisnuanggara/daftar-harga-rumah (tahun data tidak dicantumkan di file).

## 3. Tujuan dan Non-Tujuan

### 3.1 Tujuan

- Mendemonstrasikan hasil laporan secara interaktif untuk presentasi/penilaian mata kuliah.
- Memungkinkan pengguna memasukkan spesifikasi rumah lalu mendapat estimasi harga dan segmen.
- Menampilkan EDA dan evaluasi model yang konsisten dengan laporan.
- Menyampaikan keterbatasan model secara jujur di antarmuka (lihat Bagian 9).

### 3.2 Di luar lingkup (versi ini)

- Pemilihan skenario data A/C/D (hanya skenario B).
- Upload dataset pengguna dan pelatihan ulang model.
- Data Batam (belum dianalisis di laporan).
- Model non-linear (Random Forest, Gradient Boosting) dan model per segmen.
- Login/akun pengguna, database, dan API terpisah.
- Fitur kawasan dari judul iklan (Tabel 6.3 hanya eksperimen, tidak masuk model akhir).

## 4. Pengguna

| Pengguna | Kebutuhan |
| --- | --- |
| Dosen/penilai | Melihat bahwa implementasi sesuai laporan dan angkanya cocok |
| Anggota kelompok (presenter) | Demo cepat: input rumah, lihat prediksi, segmen, grafik |
| Pengguna umum (calon pembeli/penjual) | Gambaran kasar harga dan segmen rumah di kawasan data |

## 5. Teknologi dan Struktur Proyek

- Python 3.10+, **Streamlit** (multipage), pandas, numpy, scikit-learn, scipy, statsmodels (untuk p-value dan VIF), plotly **atau** matplotlib/seaborn (pilih satu dan konsisten), openpyxl (baca xlsx), joblib.
- Versi pustaka dikunci di `requirements.txt`.
- Pelatihan model dilakukan di skrip terpisah (`train.py`), hasilnya disimpan ke folder `artifacts/`. Aplikasi hanya **memuat** artefak, tidak melatih ulang saat dibuka.

```
project/
  app.py                      # halaman beranda / navigasi
  pages/
    1_Prediksi_Harga.py
    2_Segmen_Rumah.py
    3_Dashboard_EDA.py
    4_Evaluasi_Model.py
  src/
    data.py                   # load + build dataset B
    models.py                 # fungsi train K-Means dan regresi
    evaluate.py               # metrik, CV, galat per segmen
  train.py                    # jalankan sekali, tulis artifacts/
  data/DATA_RUMAH.xlsx
  artifacts/                  # scaler.joblib, kmeans.joblib, linreg.joblib, metrics.json, dll
  tests/test_reproduksi.py    # uji angka acuan Bagian 8
  requirements.txt
  README.md
```

## 6. Pipeline Data (Skenario B)

Fungsi `build_dataset_b()` harus menghasilkan **tepat 1.007 baris** dengan langkah berikut, berurutan:

1. Baca `DATA_RUMAH.xlsx` (1.010 baris). Tidak ada missing value dan semua kolom angka bertipe integer, tidak perlu konversi.
2. **Hapus duplikat penuh**: baris identik pada NAMA RUMAH, HARGA, LB, LT, KT, KM, GRS, pertahankan kemunculan pertama. Ini menghapus NO 276 dan NO 1008 (hasil: 1.008 baris).
3. **Hapus baris NO 284** (HARGA Rp 65 miliar, LT 200, LB 300), diduga salah input. Ini satu-satunya baris yang dibuang karena dugaan salah input (hasil: 1.007 baris).
4. **Jangan** menghapus baris outlier IQR lainnya (138 baris dipertahankan, sesuai Keputusan 2 laporan).
5. **Jangan** menghapus 41 baris yang spesifikasinya sama tetapi namanya berbeda.
6. Tambahkan kolom `HARGA_PER_M2_LT = HARGA / LT`. Kolom ini hanya untuk EDA dan profil cluster, **tidak boleh** menjadi fitur regresi (data leakage).
7. Kolom NO dan NAMA RUMAH tidak dipakai sebagai fitur model.

## 7. Spesifikasi Model

### 7.1 K-Means (RM1)

- Fitur (6): `HARGA, LB, LT, KT, KM, GRS`.
- Normalisasi: `StandardScaler` (z-score) pada keenam fitur. Scaler di-*fit* pada seluruh 1.007 baris dan disimpan.
- `KMeans(n_clusters=3, n_init=10, random_state=42)`.
- **Penamaan cluster:** label mentah scikit-learn (0/1/2) tidak sama dengan penomoran laporan. Urutkan cluster berdasarkan **rata-rata HARGA menaik**, lalu beri nama:
  - Cluster 1: Menengah (kompak)
  - Cluster 2: Menengah-atas (besar)
  - Cluster 3: Mewah (sangat luas)
- Catatan laporan: istilah "menengah" dan "mewah" bersifat relatif terhadap dataset ini.
- Analisis pemilihan k: hitung inertia dan Silhouette untuk k = 2 sampai 8 (Tabel 5.1) untuk ditampilkan di halaman evaluasi. Nilai k = 3 sudah **tetap** (alasan pemilihan ada di laporan Bagian 5.2).

### 7.2 Regresi Linear (RM2 dan RM3)

- Target: `HARGA`. Fitur (5): `LB, LT, KT, KM, GRS`, **satuan asli tanpa standarisasi**.
- `train_test_split(test_size=0.2, random_state=42)` menghasilkan 805 data latih dan 202 data uji.
- `LinearRegression()` di-*fit* pada data latih (lihat keputusan D2 di Bagian 10).
- Validasi silang: `KFold(n_splits=5, shuffle=True, random_state=42)`, metrik R².
- Galat per segmen: prediksi dari `cross_val_predict` dengan KFold yang sama pada seluruh baris, lalu dirinci per cluster (MAE, MAE/rata-rata harga, bias = prediksi - aktual).
- p-value dan VIF dihitung dengan statsmodels (OLS dengan konstanta) untuk Tabel 5.3.

## 8. Angka Acuan (Uji Penerimaan Otomatis)

Semua angka ini sudah diverifikasi dapat direproduksi dari `DATA_RUMAH.xlsx`. `tests/test_reproduksi.py` harus lolos sebelum dianggap selesai.

| Item | Nilai acuan | Toleransi |
| --- | --- | --- |
| Jumlah baris dataset B | 1.007 | tepat |
| Ukuran cluster (Menengah / Menengah-atas / Mewah) | 489 / 389 / 129 | tepat |
| Silhouette k = 3 | 0,274 | ±0,001 |
| Silhouette k = 2 | 0,502 | ±0,001 |
| Inertia k = 2 / 3 / 4 | 3.640 / 2.915 / 2.574 | ±1 |
| Rata-rata HARGA per cluster (Rp miliar) | 3,76 / 7,65 / 21,85 | ±0,01 |
| Intersep regresi | sekitar -897 juta | ±1 juta |
| Koefisien LB, LT, KT, KM, GRS (Rp juta) | 14,2 / 22,7 / -420,8 / 209,5 / 220,4 | ±0,1 |
| p-value KM / GRS | 0,096 / 0,022 | ±0,001 |
| VIF LB, LT, KT, KM, GRS | 2,70 / 2,41 / 1,93 / 2,13 / 1,40 | ±0,01 |
| R² latih / uji | 0,764 / 0,732 | ±0,001 |
| MAE uji / RMSE uji (Rp miliar) | 1,85 / 3,34 | ±0,01 |
| R² validasi silang per lipatan | 0,73; 0,69; 0,72; 0,84; 0,68 (rata-rata 0,732) | ±0,01 |
| MAE per segmen (Rp miliar) | 0,97 / 1,90 / 6,44 | ±0,01 |
| Bias per segmen (Rp miliar) | +0,20 / +0,10 / -1,20 | ±0,01 |
| Korelasi dengan HARGA: LT, LB, GRS, KM, KT | 0,84 / 0,77 / 0,49 / 0,40 / 0,33 | ±0,01 |

## 9. Kebutuhan Fungsional per Halaman

### 9.0 Beranda (`app.py`)

- Judul, deskripsi singkat proyek, sumber data (Kaggle, URL), jumlah data (1.007 baris setelah cleaning).
- **Kotak keterbatasan** yang tampil jelas: data hanya satu kawasan (dominan Tebet, Jakarta Selatan), berupa **harga penawaran** (bukan harga transaksi), model linear tidak menangkap hubungan non-linear, dan tidak ada variabel lokasi terstruktur, kondisi, atau umur bangunan.
- Navigasi ke empat halaman.

### 9.1 Prediksi Harga

- **Input:** LB (m²), LT (m²), KT, KM, GRS. Semuanya bilangan bulat.
- **Batas input** diambil dari min/maks dataset B: LB 40-1.126, LT 25-1.400, KT 2-10, KM 1-10, GRS 0-10. Nilai default memakai median dataset.
- **Output:**
  - Estimasi harga dalam Rupiah dan Rp miliar.
  - Rentang indikatif berdasarkan MAE model (±Rp 1,85 miliar), diberi label "galat rata-rata model", **bukan** interval kepercayaan statistik.
  - Segmen rumah (lihat 9.2) dan harga rata-rata/median segmen tersebut sebagai pembanding.
  - Peringatan khusus bila segmen = Mewah: model cenderung meremehkan harga rumah mewah (MAE Rp 6,44 miliar, bias -Rp 1,20 miliar).
  - Peringatan bila kombinasi input berada di luar rentang data latih.
- **Rincian kontribusi:** tabel koefisien yang dikalikan input (intersep + tiap fitur), agar prediksi transparan.
- Catatan wajib di halaman: koefisien KT bernilai negatif (-Rp 420,8 juta) sebagai **efek bersyarat**, bukan berarti menambah kamar tidur menurunkan harga. Koefisien KM tidak signifikan (p = 0,096).

### 9.2 Segmen Rumah

- Menampilkan segmen hasil K-Means untuk sebuah rumah, plus **profil ketiga segmen** (Tabel 5.2): jumlah dan persen rumah, harga rata-rata dan median, rata-rata LB, LT, KT, KM, GRS, serta median harga per m² tanah (27,5 / 31,7 / 37,7 juta).
- Visualisasi: sebaran cluster pada 2 komponen utama (PCA, Gambar 5.2 kiri) dan pusat cluster dalam z-score (Gambar 5.2 kanan). Posisi rumah input ditandai pada plot PCA.
- Catatan jujur: Silhouette 0,274 berarti segmen bersifat praktis, bukan kelompok alami yang terpisah tegas, dan batas Cluster 1 dan 2 berhimpit.
- Cara menentukan segmen untuk input baru: lihat keputusan **D1** di Bagian 10. Karena K-Means memakai HARGA sebagai fitur, input LB-LT-KT-KM-GRS saja belum cukup tanpa keputusan tersebut.
- Tabel data per segmen (dapat difilter menurut segmen) dengan opsi unduh CSV.

### 9.3 Dashboard EDA

Seluruh grafik memakai dataset B (1.007 baris).

- Statistik deskriptif (format seperti Tabel 2.3; harga dalam Rp miliar).
- Histogram dan boxplot HARGA (skewness sekitar 2,45; Gambar 4.1).
- Scatter LT vs HARGA dan LB vs HARGA (Gambar 4.2).
- Sebaran dan median harga per jumlah kamar tidur (Gambar 4.3), dengan catatan kelompok KT besar berisi sedikit data (KT = 10 hanya 11 rumah).
- Heatmap korelasi Pearson (Gambar 4.4) dan tabel korelasi fitur dengan HARGA (Tabel 4.1).
- Ringkasan insight dari Bagian 4.4 laporan.
- Filter interaktif opsional menurut segmen.

### 9.4 Evaluasi Model

- **K-Means:** grafik Elbow dan Silhouette untuk k = 2 sampai 8 (Gambar 5.1, Tabel 5.1) beserta penjelasan mengapa k = 3 dipilih padahal Silhouette tertinggi di k = 2 (0,502).
- **Regresi:** persamaan model, Tabel 5.3 (koefisien, p-value, VIF), Tabel 6.1 (R² latih/uji, MAE, RMSE, R² validasi silang per lipatan, rentang 0,68-0,84).
- **Galat per segmen:** Tabel 6.2 dan grafik aktual vs prediksi serta MAE per segmen (Gambar 6.1).
- Kalimat kesimpulan: model menjelaskan sekitar 73% variasi harga, cukup untuk gambaran umum tetapi belum presisi.

## 10. Keputusan yang Masih Terbuka (Perlu Konfirmasi Kelompok)

Hal-hal berikut **tidak tertulis di laporan** sehingga tidak boleh diputuskan sendiri oleh Codex. Setiap butir disertai usulan; mohon dikonfirmasi.

| Kode | Pertanyaan | Mengapa penting | Usulan |
| --- | --- | --- | --- |
| **D1** | Bagaimana menentukan segmen untuk rumah baru, karena K-Means memakai HARGA sebagai salah satu dari 6 fitur sedangkan input prediksi tidak berisi harga? | Tanpa ini fitur segmen tidak bisa dibuat sesuai laporan | Sediakan field HARGA opsional (harga yang ditawarkan). Jika diisi, segmen ditentukan dari 6 fitur sesuai laporan. Jika kosong, pakai harga hasil prediksi regresi sebagai pengganti, dengan label jelas bahwa ini estimasi. Alternatif: melatih K-Means 5 fitur tanpa HARGA, tetapi itu **menyimpang dari laporan** |
| **D2** | Model regresi yang dipasang di website: yang dilatih pada 805 data latih (sama dengan laporan) atau di-*refit* pada seluruh 1.007 baris? | Hasil refit berbeda (intersep sekitar -605 juta dan koefisien KT sekitar -541 juta), sehingga tidak cocok dengan Tabel 5.3 | Pakai model data latih 805 baris agar website identik dengan laporan |
| **D3** | Bagaimana jika prediksi bernilai negatif (mungkin pada rumah sangat kecil, misalnya LB 40, LT 25, KT 2, KM 1, GRS 0 menghasilkan sekitar -Rp 0,3 miliar)? | Intersep negatif membuat hasil tidak masuk akal pada ujung bawah | Tampilkan peringatan "di luar jangkauan model yang andal" dan jangan menampilkan harga negatif sebagai estimasi |
| **D4** | Apakah Tabel 3.2 (perbandingan skenario A/B/C/D) ditampilkan sebagai tabel statis di halaman evaluasi? | Pengguna memilih skenario B saja, tetapi tabel ini bagian dari laporan | Tampilkan sebagai tabel statis berisi angka laporan, tanpa menjalankan skenario lain |
| **D5** | Target deployment: dijalankan lokal saja, atau di-*deploy* (misalnya Streamlit Community Cloud)? | Memengaruhi struktur repo dan cara memuat data/artefak | Awalnya lokal (`streamlit run app.py`), siap di-deploy |
| **D6** | Bahasa dan identitas: apakah antarmuka sepenuhnya berbahasa Indonesia, dan apakah perlu nama kelompok, anggota, dan mata kuliah di beranda? | Konten beranda | Bahasa Indonesia penuh; nama kelompok diisi manual oleh kelompok |
| **D7** | Library grafik pilihan: Plotly (interaktif) atau Matplotlib/Seaborn (statis, mirip gambar laporan)? | Konsistensi tampilan | Plotly untuk interaktivitas |

## 11. Kebutuhan Non-Fungsional

- **Reproduksibilitas:** semua random\_state = 42, versi pustaka dikunci, hasil identik antar mesin.
- **Performa:** halaman termuat dalam waktu wajar (target di bawah 3 detik setelah artefak di-cache). Gunakan `st.cache_data` dan `st.cache_resource`.
- **Validasi input:** menolak nilai di luar tipe/rentang dengan pesan yang jelas.
- **Kejujuran informasi:** setiap halaman prediksi dan segmen menampilkan keterbatasan Bagian 9.0. Tidak boleh ada klaim sebab-akibat dari korelasi atau koefisien.
- **Kode:** fungsi bertipe jelas, docstring singkat, tanpa nilai angka acuan yang di-*hardcode* di UI (semua dihitung dari data/artefak).
- **Responsif:** layout `wide`, dapat dibaca di laptop untuk presentasi.

## 12. Tahapan Pengerjaan untuk Codex

Kerjakan berurutan dan jalankan uji di setiap akhir tahap.

1. **Setup:** buat struktur folder, `requirements.txt`, salin `DATA_RUMAH.xlsx` ke `data/`.
2. **Data:** implementasi `build_dataset_b()`. Uji: 1.007 baris, NO 276, 284, 1008 tidak ada.
3. **Model:** implementasi `train.py` (K-Means, regresi, CV, galat per segmen, PCA, korelasi, statistik deskriptif) dan simpan ke `artifacts/`. Uji: seluruh angka Bagian 8 lolos.
4. **Halaman Evaluasi dan EDA** (hanya membaca artefak dan data).
5. **Halaman Prediksi dan Segmen** (setelah D1-D3 dikonfirmasi).
6. **Beranda, keterbatasan, README** (cara instalasi, `python train.py`, `streamlit run app.py`).
7. **Pengujian akhir:** jalankan `pytest`, buka semua halaman tanpa galat, cocokkan visual dengan laporan.

## 13. Kriteria Selesai (Definition of Done)

- [ ] `pytest tests/test_reproduksi.py` lolos untuk semua angka di Bagian 8.
- [ ] Empat halaman berjalan tanpa galat dengan `streamlit run app.py`.
- [ ] Input rumah menghasilkan prediksi harga, segmen, dan peringatan sesuai Bagian 9.1-9.2.
- [ ] Keterbatasan dan catatan KT negatif tampil di antarmuka.
- [ ] Seluruh keputusan D1-D7 sudah dikonfirmasi dan tercermin di kode.
- [ ] README menjelaskan cara menjalankan dari nol.

## 14. Instruksi Khusus untuk Codex (salin ke AGENTS.md)

- Baca dokumen PRD ini sepenuhnya sebelum menulis kode.
- Jangan menambah fitur, mengubah parameter model, atau mengganti keputusan cleaning di luar PRD.
- Jangan memakai `HARGA_PER_M2_LT` sebagai fitur regresi.
- Jangan memakai label cluster mentah scikit-learn di UI; selalu petakan ke nama segmen berdasarkan urutan rata-rata harga.
- Bila angka hasil kode tidak cocok dengan Bagian 8, **jangan menyesuaikan angka**; periksa kembali pipeline lalu laporkan penyebabnya.
- Bila ada instruksi yang tidak jelas atau butir Bagian 10 belum dikonfirmasi, tanyakan, jangan berasumsi.
