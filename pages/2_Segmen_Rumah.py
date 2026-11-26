"""Profil, input rumah baru, PCA, pusat cluster dan unduhan dataset."""
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data import CLUSTER_FEATURES, SEGMENTS
from src.ui import coefficient_note, content, house_form, limitations, number, pca_chart, result_summary

bundle = content("Segmen Rumah", "Segmentasi K-Means dari enam fitur: HARGA, LB, LT, KT, KM, dan GRS.")
metrics, houses = bundle["metrics"], bundle["houses"]
st.metric("Total data K-Means", number(metrics["n"], 0))
limitations()
st.caption("K-Means dilatih pada seluruh dataset setelah cleaning. Untuk rumah baru, aplikasi menghitung harga dari lima spesifikasi dan memakai hasilnya untuk menentukan segmen.")
result = house_form(metrics, "segment")
if result:
    result_summary(result, metrics)
coefficient_note(metrics)

st.subheader("Profil tiga segmen")
profiles = pd.DataFrame(metrics["profiles"])
for col in ["Harga rata-rata", "Harga median"]:
    profiles[col] /= 1e9
profiles["Median harga per m² tanah"] /= 1e6
profiles = profiles.rename(columns={"Harga rata-rata": "Harga rata-rata (Rp miliar)", "Harga median": "Harga median (Rp miliar)",
                                    "Median harga per m² tanah": "Median harga/m² tanah (Rp juta)",
                                    **{f: f"Rata-rata {f}" for f in ["LB", "LT", "KT", "KM", "GRS"]}})
st.dataframe(profiles, hide_index=True, use_container_width=True)
st.caption("Nama segmen diurutkan berdasarkan harga rata-rata menaik. Istilah menengah dan mewah bersifat relatif terhadap dataset ini. LB dan LT dalam m².")

st.subheader("Peta segmen dan pusat cluster")
st.plotly_chart(pca_chart(houses, result), use_container_width=True)
st.caption("PCA hanya untuk visualisasi dua dimensi. K-Means tetap menggunakan enam fitur terstandarisasi; titik input memakai transformasi scaler dan PCA yang tersimpan.")
centers = pd.DataFrame(metrics["centers"]).set_index("Segmen").reindex(SEGMENTS)[CLUSTER_FEATURES]
st.plotly_chart(px.imshow(centers, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                          color_continuous_midpoint=0, labels={"color": "z-score"},
                          title="Pusat cluster dalam z-score"), use_container_width=True)
silhouette = next(r["Silhouette"] for r in metrics["sweep"] if r["k"] == 3)
st.info(f"Silhouette {number(silhouette, 3)} berarti segmen bersifat praktis, bukan kelompok alami yang "
        "terpisah tegas. Batas segmen Menengah dan Menengah-atas berhimpit.")

st.subheader("Data per segmen")
selected = st.selectbox("Filter segmen", ["Semua segmen", *SEGMENTS])
filtered = houses if selected == "Semua segmen" else houses.loc[houses.Segmen.eq(selected)]
display = filtered[["NO", "NAMA RUMAH", *CLUSTER_FEATURES, "HARGA_PER_M2_LT", "Segmen"]]
st.caption(f"{number(len(display), 0)} rumah ditampilkan.")
st.dataframe(display, hide_index=True, use_container_width=True)
st.download_button("Unduh data segmen (CSV)", data=display.to_csv(index=False).encode("utf-8-sig"),
                   file_name="data_rumah_segmen.csv", mime="text/csv")
