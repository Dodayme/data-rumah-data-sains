"""Beranda dan navigasi multipage Streamlit."""
import streamlit as st

from src.ui import content, limitations, number

def home() -> None:
    """Deskripsi proyek, identitas mudah diganti dan batas penggunaan."""
    bundle = content("Segmentasi dan Prediksi Harga Rumah",
                     "Project Data Sains · K-Means Clustering dan Regresi Linear")
    metrics = bundle["metrics"]
    st.caption("Kelompok: [NAMA KELOMPOK] · Anggota: [NAMA ANGGOTA] · Mata kuliah: [NAMA MATA KULIAH]")
    limitations()
    a, b, c = st.columns(3)
    a.metric("Rumah setelah cleaning", number(metrics["n"], 0))
    b.metric("Segmen praktis", number(len(metrics["profiles"]), 0))
    c.metric("R² uji regresi", number(metrics["r2_test"], 3))
    st.write("Aplikasi mereproduksi metode dan angka laporan BAB 1–7. Skenario B menghapus duplikat penuh "
             "dan satu baris dugaan salah input, serta mempertahankan outlier lainnya. Model dilatih "
             "terpisah melalui train.py; halaman aplikasi memuat hasil yang tersimpan.")
    st.markdown("Sumber data: [Kaggle — Daftar Harga Rumah](https://www.kaggle.com/datasets/wisnuanggara/daftar-harga-rumah), "
                "Jakarta Selatan, dominan Tebet. Tahun data tidak dicantumkan pada file.")
    st.subheader("Jelajahi hasil proyek")
    left, right = st.columns(2)
    with left:
        st.page_link("pages/1_Prediksi_Harga.py", label="Prediksi Harga", icon="🏠")
        st.write("Estimasi dari lima spesifikasi, galat rata-rata model, segmen dan rincian kontribusi.")
        st.page_link("pages/2_Segmen_Rumah.py", label="Segmen Rumah", icon="🔎")
        st.write("Profil tiga segmen, posisi rumah pada PCA dan unduhan data per segmen.")
    with right:
        st.page_link("pages/3_Dashboard_EDA.py", label="Dashboard EDA", icon="📊")
        st.write("Distribusi harga, hubungan fitur dan korelasi pada dataset B.")
        st.page_link("pages/4_Evaluasi_Model.py", label="Evaluasi Model", icon="📈")
        st.write("Elbow, Silhouette, regresi, validasi silang dan galat per segmen.")


home()
