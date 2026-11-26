"""Komponen UI bersama; hanya membaca data/artefak dan menjalankan inferensi."""
import json
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import REG_FEATURES, ROOT, SEGMENTS
from src.inference import predict_house

ARTIFACTS = ROOT / "artifacts"
COLORS = dict(zip(SEGMENTS, ["#1b8a89", "#3d69b2", "#b46c25"]))
LABELS = {"LB": "Luas bangunan (m²)", "LT": "Luas tanah (m²)",
          "KT": "Jumlah kamar tidur", "KM": "Jumlah kamar mandi", "GRS": "Jumlah garasi"}
LIMITATIONS = (
    "Data hanya mencakup satu kawasan, dominan Tebet, Jakarta Selatan, dan berisi harga "
    "penawaran, bukan harga transaksi. Model linear tidak menangkap hubungan non-linear. "
    "Variabel lokasi terstruktur, kondisi, dan umur bangunan tidak tersedia. "
    "Estimasi hanya untuk gambaran umum dan belum presisi."
)


def number(value: float, digits: int = 2) -> str:
    """Format angka Indonesia."""
    return f"{value:,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def rupiah(value: float) -> str:
    """Rupiah bulat untuk presentasi."""
    return f"Rp {number(value, 0)}"


@st.cache_data
def load_data() -> dict[str, Any]:
    """Baca seluruh masukan halaman dari artefak pelatihan."""
    return {"metrics": json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8")),
            "houses": pd.read_csv(ARTIFACTS / "rumah.csv"),
            "test": pd.read_csv(ARTIFACTS / "prediksi_uji.csv"),
            "descriptive": pd.read_csv(ARTIFACTS / "deskriptif.csv", index_col=0),
            "correlation": pd.read_csv(ARTIFACTS / "korelasi.csv", index_col=0),
            "scenarios": json.loads((ARTIFACTS / "skenario_laporan.json").read_text(encoding="utf-8"))}


@st.cache_resource
def load_models() -> dict[str, Any]:
    """Muatan model dibagi antar rerun, tanpa fit."""
    return {key: joblib.load(ARTIFACTS / f"{key}.joblib")
            for key in ("linreg", "scaler", "kmeans", "pca", "label_map")}


def content(title: str, description: str) -> dict:
    """Judul konsisten dan penanganan artefak yang belum dibangun."""
    st.set_page_config(page_title=title, page_icon="🏠", layout="wide")
    with st.sidebar:
        st.title("Data Rumah")
        st.page_link("app.py", label="Beranda")
        st.page_link("pages/1_Prediksi_Harga.py", label="Prediksi Harga")
        st.page_link("pages/2_Segmen_Rumah.py", label="Segmen Rumah")
        st.page_link("pages/3_Dashboard_EDA.py", label="Dashboard EDA")
        st.page_link("pages/4_Evaluasi_Model.py", label="Evaluasi Model")
    st.title(title)
    st.write(description)
    try:
        return load_data()
    except FileNotFoundError:
        st.error("Artefak belum tersedia. Jalankan `python train.py` dari folder project, lalu buka ulang aplikasi.")
        st.stop()


def limitations() -> None:
    """Kotak keterbatasan wajib pada beranda dan halaman inferensi."""
    st.warning("**Keterbatasan model** — " + LIMITATIONS)


def coefficient_note(metrics: dict) -> None:
    """Penjelasan bersyarat yang angkanya berasal dari artefak."""
    diag = {d["Fitur"]: d for d in metrics["diagnostics"]}
    st.info(f"Koefisien KT {rupiah(diag['KT']['Koefisien'])} merupakan efek bersyarat ketika "
            "LB, LT, KM, dan GRS dianggap tetap. Ini bukan berarti menambah kamar tidur "
            "menurunkan harga dan tidak menunjukkan sebab-akibat. "
            f"Koefisien KM tidak signifikan pada taraf 5% (p = {number(diag['KM']['p-value'], 3)}).")


def house_form(metrics: dict, key: str) -> dict | None:
    """Form integer dengan batas dan default median dataset B."""
    result_key = f"{key}_estimate_result"
    with st.form(key):
        columns = st.columns(2)
        values = {}
        for i, f in enumerate(REG_FEATURES):
            b = metrics["bounds"][f]
            with columns[i % 2]:
                values[f] = st.number_input(LABELS[f], min_value=b["min"], max_value=b["max"],
                                            value=b["median"], step=1, format="%d", key=f"{key}_{f}")
        submitted = st.form_submit_button("Hitung harga dan segmen", type="primary")
    if not submitted:
        return st.session_state.get(result_key)
    try:
        result = predict_house(values, metrics, load_models())
        st.session_state[result_key] = result
        return result
    except (ValueError, OverflowError) as error:
        st.session_state.pop(result_key, None)
        st.error(str(error))
        return None


def result_summary(result: dict, metrics: dict, *, show_price: bool = True) -> None:
    """Tampilkan hanya harga prediksi nonnegatif serta pembanding segmen."""
    if result["outside_train"]:
        st.warning("Input di luar rentang data latih: " + ", ".join(result["outside_train"]) +
                   ". Prediksi perlu ditafsirkan dengan lebih hati-hati.")
    st.caption("Batas tiap fitur mengikuti dataset B. Kombinasi baru di dalam batas tersebut juga belum tentu terwakili dalam data latih.")
    if result["prediction"] is None:
        st.warning("Prediksi di luar jangkauan model yang andal. Harga dan segmen tidak dapat ditampilkan.")
    elif show_price:
        estimate = result["prediction"]
        st.metric("Estimasi harga", rupiah(estimate),
                  help=f"Hasil regresi linear yang dilatih pada {number(metrics['n_train'], 0)} baris data.")
        st.write(f"**Rp {number(estimate / 1e9)} miliar**")
        mae = metrics["mae_test"]
        st.write(f"Rentang indikatif: {rupiah(max(0, estimate - mae))} – {rupiah(estimate + mae)}")
        st.caption(f"Galat rata-rata model: ±{rupiah(mae)}. Rentang ini bukan interval kepercayaan statistik; batas bawah dibatasi nol.")
    if result["segment"]:
        segment = result["segment"]
        st.subheader(segment)
        st.info("Segmen estimasi menggunakan harga hasil regresi dan lima spesifikasi rumah.")
        profile = next(p for p in metrics["profiles"] if p["Segmen"] == segment)
        a, b = st.columns(2)
        a.metric("Harga rata-rata segmen", rupiah(profile["Harga rata-rata"]))
        b.metric("Harga median segmen", rupiah(profile["Harga median"]))
        if segment == SEGMENTS[-1]:
            error = next(e for e in metrics["segment_errors"] if e["Segmen"] == segment)
            st.warning("Model cenderung meremehkan harga rumah mewah. "
                       f"MAE validasi silang segmen Rp {number(error['MAE'] / 1e9)} miliar; "
                       f"bias prediksi − aktual Rp {number(error['Bias'] / 1e9)} miliar.")


def pca_chart(houses: pd.DataFrame, result: dict | None = None) -> go.Figure:
    """PCA terlatih pada enam fitur; tidak ada label mentah dalam plot."""
    fig = px.scatter(houses, x="PC1", y="PC2", color="Segmen", color_discrete_map=COLORS,
                     category_orders={"Segmen": SEGMENTS}, opacity=.55, hover_data=["NO", "HARGA"],
                     labels={"PC1": "Komponen utama 1", "PC2": "Komponen utama 2"})
    if result and result["pca"] is not None:
        x, y = result["pca"]
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", name="Rumah input (harga estimasi)",
                                marker={"symbol": "star", "size": 18, "color": "#d03345", "line": {"width": 1, "color": "white"}}))
    fig.update_layout(legend_title_text="Segmen", height=500)
    return fig
