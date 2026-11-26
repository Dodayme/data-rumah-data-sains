# Status pengujian 3 November 2026

Implementasi kode tersedia, tetapi kriteria selesai PRD **belum terpenuhi**. Pelatihan lengkap, uji statsmodels, dan pembukaan semua halaman belum berhasil dijalankan karena dependensi tidak tersedia dan koneksi instalasi ditolak proxy lingkungan.

## Sumber dan cleaning

Seluruh PRD dan teks/tabel laporan BAB 1–7 telah dibaca. Pengguna menyetujui pemakaian serta penggantian nama `PRD Website Segmentasi dan Prediksi Harga Rumah.md` menjadi `docs/PRD.md`, dan `DATA RUMAH.xlsx` menjadi `data/raw/DATA_RUMAH.xlsx`.

Kelima file sumber dipindahkan, tanpa salinan ganda. SHA-256 sebelum dan sesudah pemindahan sama; hash tersimpan di `integritas_sumber.json` dan diuji otomatis. Laporan serta isi ketiga Excel tidak diubah.

`build_dataset_b()` menghasilkan 1.007 baris, menghapus NO 276, 1008 dan 284, mempertahankan 138 outlier berflag serta 41 baris dengan spesifikasi sama. CSV di `data/processed/` dihasilkan oleh fungsi tersebut.

## Hasil uji aktual

```text
python -m pytest tests/test_data.py tests/test_inference.py -q -p no:cacheprovider
14 passed

python -m pytest -q -p no:cacheprovider --tb=line
7 failed, 14 passed, 47 errors
```

Log lengkap: `pytest_complet.txt`.

- 14 tes cleaning/inferensi lulus dengan paket cache lokal.
- 46 kasus angka acuan dan satu tes konsistensi artefak tidak dapat masuk tahap assertion karena `ModuleNotFoundError: statsmodels` pada setup evaluasi.
- Tujuh tes UI gagal karena `ModuleNotFoundError: streamlit`; tidak ada halaman yang dinyatakan berhasil dibuka.
- Plotly juga belum terpasang.
- Pemeriksaan sintaks seluruh file Python berhasil.
- `train.py` sekarang berhenti dengan pesan dependensi belum lengkap sebelum menulis artefak. Folder `artifacts/` belum berisi hasil pelatihan lengkap. Model dan metrik palsu tidak dibuat untuk menyembunyikan kegagalan ini.

## Perbandingan numerik awal

`perbandingan_awal.csv` memuat seluruh 46 angka acuan PRD Bagian 8, hasil hitung, toleransi dan metode pemeriksaannya. Seluruh hasil awal berada dalam toleransi. **Ini bukan bukti pytest reproduksi lengkap lulus atau hasil aplikasi yang sudah berjalan.**

Sebanyak 39 angka diperiksa langsung melalui pipeline data/sklearn. Tujuh angka diagnostik (dua p-value dan lima VIF) diperiksa secara matematis menggunakan rumus OLS/distribusi t dan regresi bantu VIF, karena statsmodels belum tersedia. Kode produksi tetap memakai statsmodels sesuai PRD dan belum dapat diverifikasi di lingkungan ini.

Pemeriksaan tersebut menemukan bahwa p-value sesuai data latih 805 baris, sedangkan VIF acuan cocok bila dihitung pada seluruh 1.007 baris. VIF pada data latih saja berbeda: sekitar 2,738 / 2,470 / 1,911 / 2,121 / 1,431. Dengan seluruh B, hasilnya 2,696 / 2,413 / 1,932 / 2,131 / 1,397, sesuai acuan 2,70 / 2,41 / 1,93 / 2,13 / 1,40. Implementasi diagnostik diperbaiki berdasarkan temuan ini; regresi produksi tetap fit pada 805 baris.

Versi cache lokal yang dipakai untuk pemeriksaan awal:

| Pustaka | Versi |
| --- | --- |
| pandas | 2.2.3 |
| numpy | 2.2.6 |
| scikit-learn | 1.6.1 |
| scipy | 1.18.1 |
| joblib | 1.6.0 |
| openpyxl | 3.1.5 |
| pytest | 8.3.5 |

Versi ini **belum sama seluruhnya dengan requirements.txt**. Instalasi versi terkunci dan verifikasi final masih perlu berhasil sebelum klaim reproduksibilitas antarlingkungan. Angka acuan dan toleransi tes tidak diubah.

## Kendala lingkungan

Python sistem awal hanya berisi pip. Pembuatan venv mengalami kegagalan ensurepip. Instalasi menggunakan pip sistem ke venv kemudian dicoba. Konfigurasi awal pip memuat PIP_NO_INDEX; percobaan koneksi ke indeks PyPI juga gagal dengan ProxyError/WinError 10061. Sebagian dependensi berhasil dipasang dari cache wheel lokal, tetapi Streamlit, Plotly dan statsmodels tidak ditemukan dalam cache maupun lingkungan Python lokal yang diperiksa.

Tidak diperlukan keputusan produk tambahan: D1–D7 telah ditentukan pengguna. Yang belum selesai adalah pemenuhan dependensi dan verifikasi runtime.

## Langkah verifikasi berikutnya setelah dependensi tersedia

```powershell
python -m pip install -r requirements.txt
python train.py
python -m pytest -q
streamlit run app.py
```

Setelah berhasil, periksa seluruh halaman, jalankan alur harga opsional/negatif, dan gunakan `perbandingan_reproduksi.csv` yang dihasilkan tes lengkap sebagai bukti penerimaan. Status ini perlu diperbarui berdasarkan hasil nyata tersebut.
