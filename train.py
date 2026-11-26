"""Jalankan sekali: python train.py. Aplikasi tidak pernah melatih model."""
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import joblib
import pandas as pd

from src.data import CLUSTER_FEATURES, RAW, ROOT, build_dataset_b
from src.evaluate import evaluate
from src.models import train_models


def extract_scenario_table() -> list[list[str]]:
    """Ambil Tabel 3.2 verbatim dari laporan; skenario lain tidak dilatih."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(ROOT / "docs/Laporan_Project_Data_Sains_BAB1-7.docx") as archive:
        body = ET.fromstring(archive.read("word/document.xml")).find("w:body", ns)
    found = False
    for node in body:
        text = "".join(t.text or "" for t in node.findall(".//w:t", ns))
        if text.startswith("Tabel 3.2 Perbandingan empat skenario data"):
            found = True
        elif found and node.tag.endswith("}tbl"):
            return [["".join(t.text or "" for t in cell.findall(".//w:t", ns))
                     for cell in row.findall("w:tc", ns)] for row in node.findall("w:tr", ns)]
    raise ValueError("Tabel 3.2 tidak ditemukan dalam laporan asli.")


def main() -> None:
    """Bangun dataset, model, metrik dan masukan plot secara deterministik."""
    missing = [name for name in ("statsmodels", "streamlit", "plotly")
               if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit("Dependensi belum lengkap: " + ", ".join(missing) +
                         ". Pasang requirements.txt sebelum membangun artefak.")
    data = build_dataset_b()
    fitted = train_models(data)
    metrics, enriched, test = evaluate(data, fitted)
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    for key in ("scaler", "kmeans", "linreg", "pca", "label_map"):
        joblib.dump(fitted[key], output / f"{key}.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    table = extract_scenario_table()
    (output / "skenario_laporan.json").write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    enriched.to_csv(output / "rumah.csv", index=False)
    test.to_csv(output / "prediksi_uji.csv", index=False)
    data[CLUSTER_FEATURES].corr().to_csv(output / "korelasi.csv")
    stats = data[CLUSTER_FEATURES].copy()
    stats["HARGA"] = stats.HARGA / 1e9
    stats.describe().T.to_csv(output / "deskriptif.csv")
    packages = ["streamlit", "pandas", "numpy", "scikit-learn", "scipy", "statsmodels", "plotly", "openpyxl", "joblib", "pytest"]
    manifest = {"versions": {p: importlib.metadata.version(p) for p in packages},
                "sumber_sha256": hashlib.sha256((RAW / "DATA_RUMAH.xlsx").read_bytes()).hexdigest(),
                "processed_sha256": hashlib.sha256((ROOT / "data/processed/data_rumah_skenario_b.csv").read_bytes()).hexdigest(),
                "regression_fit_rows": metrics["n_train"], "random_state": 42}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Artefak selesai: {metrics['n']} baris, latih/uji {metrics['n_train']}/{metrics['n_test']}.")
    print(f"R² uji={metrics['r2_test']:.6f}; CV={metrics['cv_mean']:.6f}")
    print("Selanjutnya: python -m pytest -q")


if __name__ == "__main__":
    main()
