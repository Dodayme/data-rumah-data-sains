"""Sumber tunggal dan keputusan cleaning skenario B."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "data_rumah_skenario_b.csv"
REG_FEATURES = ["LB", "LT", "KT", "KM", "GRS"]
CLUSTER_FEATURES = ["HARGA", *REG_FEATURES]
SEGMENTS = ["Menengah (kompak)", "Menengah-atas (besar)", "Mewah (sangat luas)"]


def build_dataset_b(source: Path = RAW / "DATA_RUMAH.xlsx", *, save: bool = True) -> pd.DataFrame:
    """Hapus duplikat penuh dan NO 284, pertahankan urutan dan outlier lain."""
    raw = pd.read_excel(source, sheet_name="Sheet1")
    expected = ["NO", "NAMA RUMAH", *CLUSTER_FEATURES]
    if list(raw.columns) != expected or len(raw) != 1010:
        raise ValueError("Struktur sumber berbeda dari PRD: perlu 1.010 baris dan delapan kolom asli.")
    if raw.isna().any().any():
        raise ValueError("Sumber mengandung nilai kosong; PRD tidak mengizinkan imputasi.")
    if not all(pd.api.types.is_integer_dtype(raw[c]) for c in ["NO", *CLUSTER_FEATURES]):
        raise ValueError("Kolom numerik sumber harus bertipe integer sesuai PRD.")
    duplicate = raw.duplicated(subset=["NAMA RUMAH", *CLUSTER_FEATURES], keep="first")
    if raw.loc[duplicate, "NO"].tolist() != [276, 1008]:
        raise ValueError("Identitas duplikat berbeda dari PRD; periksa sumber.")
    data = raw.loc[~duplicate & raw["NO"].ne(284)].copy().reset_index(drop=True)
    if len(data) != 1007 or data["NO"].isin([276, 284, 1008]).any():
        raise ValueError("Cleaning tidak menghasilkan skenario B yang ditetapkan.")
    data["HARGA_PER_M2_LT"] = data["HARGA"] / data["LT"]
    if save:
        PROCESSED.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(PROCESSED, index=False)
    return data
