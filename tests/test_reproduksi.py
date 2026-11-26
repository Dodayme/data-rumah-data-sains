"""Seluruh angka acuan Bagian 8 PRD; toleransi absolut dalam satuan tabel."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data import REG_FEATURES, ROOT, build_dataset_b
from src.evaluate import evaluate
from src.models import train_models


def comparison(metrics: dict) -> list[dict]:
    """Tabel acuan vs keluaran aktual; nilai acuan tidak pernah dipakai melatih model."""
    rows = []

    def add(name: str, expected: float, actual: float, tolerance: float) -> None:
        rows.append({"Item": name, "Acuan": expected, "Hasil": actual, "Toleransi": tolerance,
                     "Lulus": abs(actual - expected) <= tolerance})

    add("Jumlah baris B", 1007, metrics["n"], 0)
    for i, (n, price, mae, bias) in enumerate(zip([489, 389, 129], [3.76, 7.65, 21.85],
                                                [0.97, 1.90, 6.44], [0.20, 0.10, -1.20])):
        p, e = metrics["profiles"][i], metrics["segment_errors"][i]
        add(f"Ukuran {p['Segmen']}", n, p["Jumlah"], 0)
        add(f"Harga rata-rata {p['Segmen']} (miliar)", price, p["Harga rata-rata"] / 1e9, .01)
        add(f"MAE {p['Segmen']} (miliar)", mae, e["MAE"] / 1e9, .01)
        add(f"Bias {p['Segmen']} (miliar)", bias, e["Bias"] / 1e9, .01)
    sweep = {r["k"]: r for r in metrics["sweep"]}
    for k, score in [(3, .274), (2, .502)]:
        add(f"Silhouette k={k}", score, sweep[k]["Silhouette"], .001)
    for k, inertia in [(2, 3640), (3, 2915), (4, 2574)]:
        add(f"Inertia k={k}", inertia, sweep[k]["Inertia"], 1)
    add("Intersep (juta)", -897, metrics["intercept"] / 1e6, 1)
    for d, coef, vif in zip(metrics["diagnostics"], [14.2, 22.7, -420.8, 209.5, 220.4],
                            [2.70, 2.41, 1.93, 2.13, 1.40]):
        add(f"Koefisien {d['Fitur']} (juta)", coef, d["Koefisien"] / 1e6, .1)
        add(f"VIF {d['Fitur']}", vif, d["VIF"], .01)
    diag = {d["Fitur"]: d for d in metrics["diagnostics"]}
    for f, p in [("KM", .096), ("GRS", .022)]:
        add(f"p-value {f}", p, diag[f]["p-value"], .001)
    for key, expected in [("r2_train", .764), ("r2_test", .732)]:
        add(key, expected, metrics[key], .001)
    for key, expected in [("mae_test", 1.85), ("rmse_test", 3.34)]:
        add(f"{key} (miliar)", expected, metrics[key] / 1e9, .01)
    for i, expected in enumerate([.73, .69, .72, .84, .68]):
        add(f"R² CV lipatan {i + 1}", expected, metrics["cv_r2"][i], .01)
    add("R² CV rata-rata", .732, metrics["cv_mean"], .01)
    for f, expected in [("LT", .84), ("LB", .77), ("GRS", .49), ("KM", .40), ("KT", .33)]:
        add(f"Korelasi {f} dengan HARGA", expected, metrics["correlation_price"][f], .01)
    return rows


@pytest.fixture(scope="module")
def reproduced() -> tuple:
    data = build_dataset_b(save=False)
    fitted = train_models(data)
    metrics, enriched, test = evaluate(data, fitted)
    return data, fitted, metrics, enriched, test


# Tiap item Bagian 8 dilaporkan sebagai kasus pytest terpisah.
@pytest.mark.parametrize("index", range(46))
def test_seluruh_angka_acuan(reproduced: tuple, index: int) -> None:
    rows = comparison(reproduced[2])
    row = rows[index]
    assert row["Lulus"], row


def test_model_dan_artefak(reproduced: tuple) -> None:
    import joblib

    data, fitted, metrics, _, _ = reproduced
    assert metrics["n_train"] == 805 and metrics["n_test"] == 202
    assert list(fitted["linreg"].feature_names_in_) == REG_FEATURES
    assert "HARGA_PER_M2_LT" not in fitted["linreg"].feature_names_in_
    assert fitted["scaler"].n_samples_seen_ == 1007
    saved = json.loads((ROOT / "artifacts/metrics.json").read_text(encoding="utf-8"))
    for a, b in zip(comparison(metrics), comparison(saved)):
        assert a["Item"] == b["Item"]
        assert a["Hasil"] == pytest.approx(b["Hasil"], abs=1e-9)
    model = joblib.load(ROOT / "artifacts/linreg.joblib")
    np.testing.assert_allclose(model.predict(data[REG_FEATURES]), fitted["linreg"].predict(data[REG_FEATURES]))
    pd.DataFrame(comparison(metrics)).to_csv(ROOT / "docs/perbandingan_reproduksi.csv", index=False)
