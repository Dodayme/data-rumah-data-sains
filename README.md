# Segmentasi dan Prediksi Harga Rumah

Aplikasi Streamlit berbahasa Indonesia untuk mereproduksi Laporan Project Data Sains BAB 1-7: segmentasi K-Means dan prediksi harga dengan regresi linear. Grafik menggunakan Plotly. Rancangan awal tercatat di `docs/PRD.md`. Alur formulir setelah revisi dijelaskan di bagian Metode dan keputusan.

## Cara menjalankan

Gunakan Python 3.12, atau Python 3.10–3.12 yang kompatibel dengan versi pustaka terkunci. Buka terminal di folder `project`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python -m pytest -q
streamlit run app.py
```

Jika aktivasi PowerShell dibatasi, gunakan executable langsung tanpa mengubah kebijakan sistem:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Pelatihan menulis CSV dataset B dan seluruh artefak. Saat aplikasi dibuka tidak ada pelatihan atau cleaning ulang. Jika artefak belum tersedia, halaman menampilkan instruksi menjalankan `python train.py`. Untuk deployment, pasang dependensi dan jalankan pelatihan dalam tahap persiapan, lalu gunakan `app.py` sebagai entrypoint.

Status pengujian nyata pada lingkungan pengerjaan dicatat dalam `docs/STATUS_PENGUJIAN.md`. Kode halaman yang tersedia belum berarti seluruh pengujian sudah lulus.

## Struktur Folder

```text
project/
├── README.md
├── AGENTS.md
├── requirements.txt
├── pytest.ini
├── app.py
├── train.py
├── .streamlit/config.toml
├── pages/
│   ├── 1_Prediksi_Harga.py
│   ├── 2_Segmen_Rumah.py
│   ├── 3_Dashboard_EDA.py
│   └── 4_Evaluasi_Model.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── evaluate.py
│   ├── inference.py
│   └── ui.py
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_inference.py
│   ├── test_reproduksi.py
│   └── test_ui.py
├── artifacts/
├── data/
│   ├── raw/
│   │   ├── DATA_RUMAH.xlsx
│   │   ├── Data_Rumah_Cleaning_1010.xlsx
│   │   └── Data_Rumah_C_Tanpa_Outlier.xlsx
│   └── processed/
│       └── data_rumah_skenario_b.csv
└── docs/
    ├── PRD.md
    ├── Laporan_Project_Data_Sains_BAB1-7.docx
    ├── integritas_sumber.json
    └── STATUS_PENGUJIAN.md
```

| Lokasi | Fungsi |
| --- | --- |
| `app.py` | Beranda, identitas kelompok dan akses empat halaman. |
| `pages/` | Prediksi harga, segmentasi, eksplorasi, dan evaluasi. |
| `src/data.py` | `build_dataset_b()`, jalur sumber dan daftar fitur. |
| `src/models.py` | Pelatihan K-Means, scaler, regresi 805 baris dan PCA. |
| `src/evaluate.py` | CV, prediksi di luar lipatan, OLS, VIF dan ringkasan angka. |
| `src/inference.py` | Validasi input serta inferensi harga/segmen tanpa fit. |
| `src/ui.py` | Pembacaan artefak dengan cache, formulir dan tampilan bersama. |
| `src/__init__.py` | Menjadikan `src` sebagai paket Python. |
| `train.py` | Menjalankan pipeline dan menyimpan keluaran di `artifacts/`. |
| `artifacts/` | Hasil pelatihan yang dibaca aplikasi; rincian di bawah. |
| `data/raw/` | Satu lokasi untuk ketiga Excel asli; tidak pernah ditulis ulang. |
| `data/processed/` | Dataset B hasil kode, bukan hasil edit manual. |
| `docs/` | PRD, laporan asli, hash sumber dan bukti pengujian. |
| `tests/test_reproduksi.py` | Semua 46 angka acuan PRD Bagian 8, dengan toleransi aslinya. |
| `tests/test_data.py` | Cleaning, 138 outlier tetap ada, 41 spesifikasi sama tetap ada dan hash sumber. |
| `tests/test_inference.py` | Validasi input, segmentasi dari harga prediksi, prediksi negatif dan rincian kontribusi. |
| `tests/test_ui.py` | Uji beranda, empat halaman, jumlah data, formulir dan prediksi negatif melalui AppTest. |
| `tests/conftest.py`, `pytest.ini` | Konfigurasi impor dan penemuan tes. |
| `AGENTS.md` | Salinan instruksi PRD Bagian 14. |
| `requirements.txt` | Versi dependensi langsung dikunci. |
| `.streamlit/config.toml` | Tema, navigasi Indonesia dan konfigurasi tampilan lokal. |
| `.gitignore` | Mengecualikan lingkungan virtual, cache dan dependensi sementara. |

Keluaran `train.py` dalam `artifacts/`:

- `scaler.joblib`, `kmeans.joblib`, `linreg.joblib`, `pca.joblib`, `label_map.joblib`: model dan pemetaan nama segmen.
- `metrics.json`: metrik regresi, CV, galat per segmen, profil, diagnostik OLS/VIF, batas input dan indeks pembagian.
- `rumah.csv`: data B beserta nama segmen, koordinat PCA dan prediksi CV.
- `prediksi_uji.csv`: aktual/prediksi pada 202 data uji.
- `korelasi.csv`, `deskriptif.csv`: bahan grafik dan tabel EDA.
- `skenario_laporan.json`: Tabel 3.2 yang dibaca dari laporan, ditampilkan statis sesuai D4.
- `manifest.json`: versi pustaka, hash sumber/CSV, seed dan jumlah data latih.

Setelah uji reproduksi lengkap berhasil, `docs/perbandingan_reproduksi.csv` berisi seluruh acuan versus hasil aktual. Bukti pemeriksaan awal, bila tersedia, diberi nama berbeda dan tidak dianggap sebagai pengujian aplikasi lengkap.

## Sumber Data

Dataset [Kaggle — Daftar Harga Rumah](https://www.kaggle.com/datasets/wisnuanggara/daftar-harga-rumah) berisi iklan rumah Jakarta Selatan, dominan Tebet. Tahun data tidak dicantumkan pada file. Harga merupakan harga penawaran dan bukan harga transaksi.

`DATA_RUMAH.xlsx` adalah sumber utama 1.010 baris. Nama semula `DATA RUMAH.xlsx` diganti saat pemindahan atas persetujuan pengguna, tanpa mengubah isi. `Data_Rumah_Cleaning_1010.xlsx` hanya referensi flag cleaning; kolom keputusan tidak dijadikan sumber akhir. `Data_Rumah_C_Tanpa_Outlier.xlsx` adalah arsip skenario C yang tidak dibaca aplikasi/pelatihan. Tidak ada salinan ganda dari file asli. Hash sebelum pemindahan dicatat di `docs/integritas_sumber.json` dan diuji ulang.

`build_dataset_b()` mempertahankan urutan baris, menghapus duplikat penuh NO 276 dan 1008, lalu NO 284. Hasilnya 1.007 baris. Outlier IQR lainnya dan spesifikasi sama dengan nama berbeda tetap dipertahankan. `HARGA_PER_M2_LT` hanya untuk EDA/profil, tidak menjadi fitur regresi.

## Metode dan keputusan

K-Means menggunakan HARGA, LB, LT, KT, KM, GRS dengan StandardScaler, k=3, n_init=10, random_state=42. Semua kandidat k=2–8 dihitung. Nama segmen dipetakan berdasarkan harga rata-rata menaik. PCA hanya memvisualisasikan data, bukan menjadi fitur K-Means.

Regresi memakai LB, LT, KT, KM, GRS dalam satuan asli. Pembagian 80:20 dengan random_state=42 menghasilkan 805/202 baris. Model yang dipasang tetap hasil fit pada 805 data latih, tanpa refit pada seluruh data. KFold 5 lipatan memakai shuffle=True dan random_state=42. Galat per segmen berasal dari cross_val_predict pada seluruh dataset. OLS dengan konstanta dan p-value memakai data latih. VIF memakai lima fitur seluruh dataset B dengan konstanta: pemeriksaan matematis menunjukkan cakupan ini mereproduksi acuan 2,70/2,41/1,93/2,13/1,40, sedangkan VIF data latih saja berbeda. Perhitungan produksi tetap menggunakan statsmodels.

Formulir Prediksi Harga dan Segmen Rumah meminta lima spesifikasi. Setiap pengisian memprediksi harga satu rumah. K-Means menggunakan hasil regresi sebagai HARGA untuk rumah baru dan menampilkan label segmen estimasi. Jika regresi menghasilkan harga negatif, aplikasi menampilkan peringatan pada hasil harga dan segmen.

Halaman Segmen Rumah dan bagian K-Means di Evaluasi Model menampilkan jumlah rumah yang digunakan untuk melatih K-Means. Halaman Prediksi Harga menampilkan total dataset serta jumlah baris latih dan baris uji yang digunakan untuk mengevaluasi prediksi.

Rentang ±MAE menunjukkan galat rata-rata model. Koefisien KT negatif dijelaskan sebagai efek bersyarat.

Identitas kelompok, anggota dan mata kuliah dapat diganti pada placeholder di `app.py`. Revisi formulir memperbarui keputusan D1 dari rancangan awal.

## Pengujian

```powershell
python -m pytest tests/test_data.py -q
python -m pytest tests/test_reproduksi.py -q
python -m pytest -q
```

Jika angka berbeda, periksa sumber, urutan cleaning, urutan fitur, split, versi pustaka dan pemetaan segmen. Jangan mengganti angka acuan atau melonggarkan toleransi. Tes UI menggunakan [AppTest resmi Streamlit 1.40](https://docs.streamlit.io/1.40.0/develop/api-reference/app-testing/st.testing.v1.apptest) dan navigasi multipage berbasis folder `pages/`.
