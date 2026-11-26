"""Eksplorasi dataset B dari artefak yang sudah dibangun."""
import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui import content, number

bundle = content("Dashboard EDA", "Distribusi harga, karakteristik rumah, dan keterkaitan fitur pada skenario B.")
data, metrics = bundle["houses"], bundle["metrics"]
chart = data.assign(**{"Harga (Rp miliar)": data.HARGA / 1e9})
a, b, c = st.columns(3)
a.metric("Jumlah rumah", number(len(data), 0))
b.metric("Harga rata-rata (Rp miliar)", number(data.HARGA.mean() / 1e9))
c.metric("Harga median (Rp miliar)", number(data.HARGA.median() / 1e9))
st.subheader("Statistik deskriptif")
descriptive = bundle["descriptive"].rename(index={"HARGA": "HARGA (Rp miliar)"},
    columns={"count": "Jumlah", "mean": "Rata-rata", "std": "Simpangan baku", "min": "Minimum",
             "25%": "Q1", "50%": "Median", "75%": "Q3", "max": "Maksimum"})
st.dataframe(descriptive, use_container_width=True)
st.caption("Format mengikuti Tabel 2.3, tetapi seluruh statistik di sini berasal dari dataset B setelah cleaning.")

st.subheader("Distribusi harga")
left, right = st.columns(2)
left.plotly_chart(px.histogram(chart, x="Harga (Rp miliar)", nbins=40, title="Histogram harga",
                              labels={"count": "Jumlah rumah"}).update_layout(yaxis_title="Jumlah rumah"), use_container_width=True)
right.plotly_chart(px.box(chart, y="Harga (Rp miliar)", title="Boxplot harga"), use_container_width=True)
st.write(f"Skewness harga {number(metrics['skewness_price'])}: distribusi miring ke kanan. "
         "Harga rata-rata lebih tinggi daripada median; sebagian kecil rumah mahal membentuk ekor panjang.")

st.subheader("Luas dan harga")
left, right = st.columns(2)
for container, feature, label in [(left, "LT", "Luas tanah (m²)"), (right, "LB", "Luas bangunan (m²)")]:
    container.plotly_chart(px.scatter(chart, x=feature, y="Harga (Rp miliar)", opacity=.5,
                                      hover_data=["NO"], labels={feature: label}), use_container_width=True)

st.subheader("Harga menurut jumlah kamar tidur")
bedrooms = data.groupby("KT").HARGA.agg(Jumlah="size", Median="median").reset_index()
bedrooms["Median (Rp miliar)"] = bedrooms.Median / 1e9
left, right = st.columns(2)
left.plotly_chart(px.box(chart, x="KT", y="Harga (Rp miliar)", labels={"KT": "Jumlah kamar tidur"}), use_container_width=True)
right.plotly_chart(px.line(bedrooms, x="KT", y="Median (Rp miliar)", markers=True,
                           hover_data=["Jumlah"], labels={"KT": "Jumlah kamar tidur"}), use_container_width=True)
st.dataframe(bedrooms[["KT", "Jumlah", "Median (Rp miliar)"]], hide_index=True, use_container_width=True)
st.caption(f"Kelompok kamar tidur besar berisi sedikit data. KT = {int(data.KT.max())} hanya "
           f"{int(data.KT.eq(data.KT.max()).sum())} rumah, sehingga pola kelompok itu kurang stabil.")

st.subheader("Korelasi Pearson")
st.plotly_chart(px.imshow(bundle["correlation"], text_auto=".2f", zmin=-1, zmax=1,
                          color_continuous_scale="RdBu_r", aspect="auto",
                          labels={"color": "Korelasi"}), use_container_width=True)
correlation = pd.Series(metrics["correlation_price"], name="Korelasi dengan HARGA").sort_values(ascending=False)
st.dataframe(correlation.to_frame(), use_container_width=True)
st.info("Korelasi menunjukkan keterkaitan, bukan hubungan sebab-akibat.")

st.subheader("Insight eksplorasi")
st.write("Luas tanah dan luas bangunan paling berkaitan dengan harga dalam data ini; hubungan jumlah kamar tidur "
         "dengan harga lebih lemah. Antarfitur juga berkaitan, terutama luas bangunan dengan luas tanah dan "
         "kamar tidur dengan kamar mandi. VIF pada halaman evaluasi membantu memeriksa multikolinearitas.")
st.write("Standarisasi digunakan untuk K-Means karena perbedaan skala fitur. Harga per m² tanah hanya untuk "
         "eksplorasi dan profil segmen, serta dikecualikan dari regresi karena dihitung dari target harga. "
         "Cakupan data dominan Tebet membatasi generalisasi hasil ke wilayah lain.")
