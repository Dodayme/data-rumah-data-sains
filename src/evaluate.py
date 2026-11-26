"""Validasi silang, diagnostik OLS dan ringkasan data untuk artefak."""
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score

from src.data import CLUSTER_FEATURES, REG_FEATURES, SEGMENTS


def evaluate(data: pd.DataFrame, fitted: dict[str, Any]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """OLS data latih; VIF seluruh B mereproduksi acuan tanpa refit regresi."""
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    model = fitted["linreg"]
    test_prediction = model.predict(fitted["x_test"])
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(LinearRegression(), data[REG_FEATURES], data.HARGA,
                             cv=folds, scoring="r2")
    oof = cross_val_predict(LinearRegression(), data[REG_FEATURES], data.HARGA, cv=folds)
    design = sm.add_constant(fitted["x_train"])
    ols = sm.OLS(fitted["y_train"], design).fit()
    # VIF adalah diagnostik hubungan antarfitur, bukan fit ulang model harga.
    # Acuan 2,70/2,41/1,93/2,13/1,40 berasal dari fitur seluruh dataset B.
    vif_design = sm.add_constant(data[REG_FEATURES]).to_numpy()
    diagnostics = [{"Fitur": f, "Koefisien": float(coef),
                    "p-value": float(ols.pvalues[f]),
                    "VIF": float(variance_inflation_factor(vif_design, i + 1))}
                   for i, (f, coef) in enumerate(zip(REG_FEATURES, model.coef_))]
    profiles, errors = [], []
    enriched = data.copy()
    enriched["Segmen"] = fitted["segments"]
    enriched[["PC1", "PC2"]] = fitted["coordinates"]
    enriched["Prediksi_CV"] = oof
    for segment in SEGMENTS:
        part = enriched.loc[enriched.Segmen.eq(segment)]
        mae = mean_absolute_error(part.HARGA, part.Prediksi_CV)
        profiles.append({"Segmen": segment, "Jumlah": len(part), "Persen": len(part) / len(data) * 100,
                         "Harga rata-rata": float(part.HARGA.mean()),
                         "Harga median": float(part.HARGA.median()),
                         **{f: float(part[f].mean()) for f in REG_FEATURES},
                         "Median harga per m² tanah": float(part.HARGA_PER_M2_LT.median())})
        errors.append({"Segmen": segment, "Jumlah": len(part), "MAE": float(mae),
                       "MAE/harga rata-rata": float(mae / part.HARGA.mean()),
                       "Bias": float((part.Prediksi_CV - part.HARGA).mean())})
    centers = []
    for label, name in fitted["label_map"].items():
        centers.append({"Segmen": name, **dict(zip(CLUSTER_FEATURES,
                        fitted["kmeans"].cluster_centers_[label].tolist()))})
    test = data.loc[fitted["test_indices"], ["NO", "HARGA"]].copy()
    test["Prediksi"] = test_prediction
    test["Segmen"] = fitted["segments"].loc[test.index]
    bounds = {f: {"min": int(data[f].min()), "max": int(data[f].max()),
                   "median": int(data[f].median()),
                   "train_min": int(fitted["x_train"][f].min()),
                   "train_max": int(fitted["x_train"][f].max())} for f in REG_FEATURES}
    metrics = {"n": len(data), "n_train": len(fitted["x_train"]), "n_test": len(test),
               "r2_train": float(model.score(fitted["x_train"], fitted["y_train"])),
               "r2_test": float(r2_score(fitted["y_test"], test_prediction)),
               "mae_test": float(mean_absolute_error(fitted["y_test"], test_prediction)),
               "rmse_test": float(np.sqrt(mean_squared_error(fitted["y_test"], test_prediction))),
               "cv_r2": scores.tolist(), "cv_mean": float(scores.mean()),
               "intercept": float(model.intercept_), "diagnostics": diagnostics,
               "diagnostic_rows": {"ols": len(fitted["x_train"]), "vif": len(data)},
               "profiles": profiles, "segment_errors": errors, "sweep": fitted["sweep"],
               "centers": centers, "bounds": bounds,
               "correlation_price": data[CLUSTER_FEATURES].corr()["HARGA"].drop("HARGA").to_dict(),
               "skewness_price": float(data.HARGA.skew()),
               "pca_variance_ratio": fitted["pca"].explained_variance_ratio_.tolist(),
               "train_NO": data.loc[fitted["train_indices"], "NO"].tolist(),
               "test_NO": test.NO.tolist()}
    return metrics, enriched, test
