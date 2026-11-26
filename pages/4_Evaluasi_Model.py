"""Evaluasi dari artefak; tidak ada pelatihan pada halaman ini."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import REG_FEATURES, SEGMENTS
from src.ui import COLORS, coefficient_note, content, number

bundle = content("Evaluasi Model", "Reproduksi hasil laporan pada skenario B, dengan pemisahan data latih dan data uji.")
m = bundle["metrics"]
st.caption(f"{m['n_train']} data latih · {m['n_test']} data uji · random_state = 42")

st.subheader("Pemilihan jumlah segmen")
st.caption(f"Total data K-Means {number(m['n'], 0)} rumah setelah cleaning.")
sweep = pd.DataFrame(m["sweep"])
left, right = st.columns(2)
left.plotly_chart(px.line(sweep, x="k", y="Inertia", markers=True, title="Elbow Method"), use_container_width=True)
right.plotly_chart(px.line(sweep, x="k", y="Silhouette", markers=True, title="Silhouette menurut k"), use_container_width=True)
st.dataframe(sweep.rename(columns={"k": "Jumlah cluster"}), hide_index=True, use_container_width=True)
best = sweep.loc[sweep.Silhouette.idxmax()]
st.write(f"Silhouette tertinggi berada pada k = {int(best.k)} ({number(best.Silhouette, 3)}). "
         "Laporan memilih k = 3 sebagai kompromi: k = 2 mencampur rumah menengah dan menengah-atas. "
         "Untuk k ≥ 3, Silhouette tertinggi ada pada k = 3; penurunan inertia mulai melandai sekitar k = 3–4, "
         "meskipun siku tidak tegas. Pemilihan ini merupakan pertimbangan praktis.")

st.subheader("Regresi linear pada satuan asli")
terms = [f"{m['intercept'] / 1e6:.3f}"]
for d in m["diagnostics"]:
    terms.append(f"{d['Koefisien'] / 1e6:+.3f} \\cdot {d['Fitur']}")
st.latex(r"\widehat{HARGA}\ (Rp\ juta) = " + " ".join(terms))
diagnostics = pd.DataFrame(m["diagnostics"])
diagnostics["Koefisien"] /= 1e6
st.dataframe(diagnostics.rename(columns={"Koefisien": "Koefisien (Rp juta)"}), hide_index=True,
             use_container_width=True, column_config={"p-value": st.column_config.NumberColumn(format="%.6f")})
st.caption(f"p-value: statsmodels OLS dengan konstanta pada {m['diagnostic_rows']['ols']} data latih. "
           f"VIF: hubungan antarfitur pada seluruh {m['diagnostic_rows']['vif']} baris dataset B dengan konstanta, "
           "sesuai angka acuan laporan. Regresi tidak memakai standarisasi atau harga per m².")
coefficient_note(m)

st.subheader("Kinerja prediksi")
columns = st.columns(4)
for col, label, value in zip(columns, ["R² latih", "R² uji", "MAE uji (Rp miliar)", "RMSE uji (Rp miliar)"],
                             [m["r2_train"], m["r2_test"], m["mae_test"] / 1e9, m["rmse_test"] / 1e9]):
    col.metric(label, number(value, 3 if label.startswith("R²") else 2))
cv = pd.DataFrame({"Lipatan": range(1, len(m["cv_r2"]) + 1), "R²": m["cv_r2"]})
st.dataframe(cv, hide_index=True, use_container_width=True)
st.write(f"Validasi silang KFold dengan pengacakan: rata-rata R² {number(m['cv_mean'], 3)}, "
         f"rentang {number(min(m['cv_r2']))}–{number(max(m['cv_r2']))}. "
         f"Model menjelaskan sekitar {number(m['r2_test'] * 100, 0)}% variasi harga pada data uji, "
         "cukup untuk gambaran umum tetapi belum presisi.")

st.subheader("Galat per segmen dari prediksi validasi silang")
errors = pd.DataFrame(m["segment_errors"])
errors["MAE"] /= 1e9
errors["Bias"] /= 1e9
errors["MAE/harga rata-rata"] *= 100
errors = errors.rename(columns={"MAE": "MAE (Rp miliar)", "Bias": "Bias (Rp miliar)",
                                "MAE/harga rata-rata": "MAE / harga rata-rata (%)"})
st.dataframe(errors, hide_index=True, use_container_width=True)
st.caption("Bias = prediksi − aktual. cross_val_predict memakai KFold yang sama pada seluruh dataset B; setiap baris diprediksi oleh model yang tidak dilatih pada baris itu.")
actual = bundle["test"].assign(Aktual=lambda d: d.HARGA / 1e9, Prediksi=lambda d: d.Prediksi / 1e9)
figure = px.scatter(actual, x="Aktual", y="Prediksi", color="Segmen", color_discrete_map=COLORS,
                    category_orders={"Segmen": SEGMENTS}, hover_data=["NO"],
                    title="Harga aktual vs prediksi — data uji", labels={"Aktual": "Aktual (Rp miliar)", "Prediksi": "Prediksi (Rp miliar)"})
lo = min(actual.Aktual.min(), actual.Prediksi.min())
hi = max(actual.Aktual.max(), actual.Prediksi.max())
figure.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Prediksi = aktual", line={"dash": "dash", "color": "gray"}))
st.plotly_chart(figure, use_container_width=True)
st.plotly_chart(px.bar(errors, x="Segmen", y="MAE (Rp miliar)", color="Segmen", color_discrete_map=COLORS,
                       title="MAE validasi silang per segmen"), use_container_width=True)
st.write("Galat dalam Rupiah paling besar pada rumah mewah. Bias negatif menunjukkan kecenderungan "
         "meremehkan harga segmen itu. Bandingkan juga galat relatif karena tingkat harga antarsegmen berbeda.")

st.subheader("Perbandingan skenario A/B/C/D — Tabel 3.2 laporan")
scenario = bundle["scenarios"]
st.dataframe(pd.DataFrame(scenario[1:], columns=scenario[0]), hide_index=True, use_container_width=True)
st.caption("Tabel statis diambil dari laporan asli. Angka A/C/D tidak dihitung ulang dan bukan hasil model aplikasi. "
           "Urutan ukuran cluster dalam tabel mengikuti laporan; profil segmen aplikasi selalu diurutkan berdasarkan harga rata-rata menaik.")
st.write("Perbedaan R² pada satu pembagian juga berkaitan dengan komposisi data uji. MAE yang lebih kecil "
         "pada skenario tanpa outlier tidak langsung berarti model lebih baik, karena rentang harganya lebih rendah dan seragam. "
         "Skenario B mempertahankan rumah mewah untuk kebutuhan segmentasi.")
