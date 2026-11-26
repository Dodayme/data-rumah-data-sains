"""Periksa kebijakan input dan estimasi dengan model asli, tanpa server UI."""
import numpy as np
import pandas as pd
import pytest

from src.data import CLUSTER_FEATURES, REG_FEATURES, build_dataset_b
from src.inference import predict_house
from src.models import train_models


@pytest.fixture(scope="module")
def inference_setup() -> tuple:
    data = build_dataset_b(save=False)
    fitted = train_models(data)
    bounds = {f: {"min": int(data[f].min()), "max": int(data[f].max()),
                   "train_min": int(fitted["x_train"][f].min()),
                   "train_max": int(fitted["x_train"][f].max())} for f in REG_FEATURES}
    values = {f: int(data[f].median()) for f in REG_FEATURES}
    return data, fitted, {"bounds": bounds}, values


def test_segmen_dari_harga_prediksi_dan_kontribusi(inference_setup: tuple) -> None:
    _, fitted, metrics, values = inference_setup
    result = predict_house(values, metrics, fitted)
    features = pd.DataFrame([{**values, "HARGA": result["prediction"]}], columns=CLUSTER_FEATURES)
    standardized = fitted["scaler"].transform(features)
    label = fitted["kmeans"].predict(standardized)[0]
    assert result["segment"] == fitted["label_map"][label]
    assert result["pca"] == pytest.approx(fitted["pca"].transform(standardized)[0])
    assert sum(c["Kontribusi (Rp)"] for c in result["contributions"]) == pytest.approx(result["prediction"])


def test_prediksi_negatif(inference_setup: tuple) -> None:
    _, fitted, metrics, _ = inference_setup
    values = {"LB": 40, "LT": 25, "KT": 2, "KM": 1, "GRS": 0}
    result = predict_house(values, metrics, fitted)
    assert result["prediction"] is None
    assert result["segment"] is None
    assert result["pca"] is None


@pytest.mark.parametrize("feature,value", [("LB", 39), ("LT", 1401), ("KT", 2.5), ("KM", True), ("GRS", -1)])
def test_input_tidak_valid(inference_setup: tuple, feature: str, value: object) -> None:
    _, fitted, metrics, values = inference_setup
    with pytest.raises(ValueError):
        predict_house({**values, feature: value}, metrics, fitted)


def test_parameter_dan_model_805_baris(inference_setup: tuple) -> None:
    data, fitted, _, _ = inference_setup
    assert len(fitted["x_train"]) == 805 and len(fitted["x_test"]) == 202
    assert fitted["kmeans"].n_clusters == 3
    assert fitted["kmeans"].n_init == 10
    assert fitted["kmeans"].random_state == 42
    assert fitted["scaler"].n_samples_seen_ == len(data)
    assert list(fitted["linreg"].feature_names_in_) == REG_FEATURES
    # Pembanding refit: koefisien model produksi wajib tetap dari pembagian 805 baris.
    from sklearn.linear_model import LinearRegression

    refit = LinearRegression().fit(data[REG_FEATURES], data.HARGA)
    assert not np.allclose(refit.coef_, fitted["linreg"].coef_)
