"""Prediksi harga dan segmen dari spesifikasi rumah."""
import pandas as pd
import streamlit as st

from src.ui import coefficient_note, content, house_form, limitations, number, result_summary

bundle = content("Prediksi Harga", "Masukkan spesifikasi rumah untuk mendapat estimasi harga dan segmen pembanding.")
metrics = bundle["metrics"]
total, train, test = st.columns(3)
total.metric("Total data", number(metrics["n"], 0))
train.metric("Data latih", number(metrics["n_train"], 0))
test.metric("Data uji prediksi", number(metrics["n_test"], 0))
st.caption("Data uji digunakan untuk mengevaluasi hasil prediksi. Setiap pengisian formulir memprediksi satu rumah.")
limitations()
result = house_form(metrics, "prediction")
if result:
    result_summary(result, metrics)
    st.subheader("Rincian kontribusi terhadap nilai linear")
    st.dataframe(pd.DataFrame(result["contributions"]), hide_index=True, use_container_width=True,
                 column_config={"Koefisien (Rp)": st.column_config.NumberColumn(format="%.0f"),
                                "Kontribusi (Rp)": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Intersep + jumlah koefisien × input = nilai linear model. Kontribusi merupakan penjelasan matematis prediksi, bukan dampak sebab-akibat.")
coefficient_note(metrics)
