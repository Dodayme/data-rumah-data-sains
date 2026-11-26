"""Inferensi tanpa pelatihan, termasuk validasi dan kebijakan harga negatif."""
from typing import Any

import numpy as np
import pandas as pd

from src.data import CLUSTER_FEATURES, REG_FEATURES


def predict_house(values: dict[str, int], metrics: dict, models: dict[str, Any]) -> dict:
    """Prediksi harga dan gunakan hasilnya untuk menentukan segmen."""
    for feature in REG_FEATURES:
        value = values[feature]
        bound = metrics["bounds"][feature]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{feature} harus bilangan bulat.")
        if not bound["min"] <= value <= bound["max"]:
            raise ValueError(f"{feature} harus antara {bound['min']} dan {bound['max']}.")
    x = pd.DataFrame([values], columns=REG_FEATURES)
    prediction = float(models["linreg"].predict(x)[0])
    outside = [f for f in REG_FEATURES
               if not metrics["bounds"][f]["train_min"] <= values[f] <= metrics["bounds"][f]["train_max"]]
    result = {"prediction": prediction if prediction >= 0 else None,
              "outside_train": outside,
              "segment": None, "pca": None,
              "contributions": [{"Komponen": "Intersep", "Kontribusi (Rp)": float(models["linreg"].intercept_)},
                                *[{"Komponen": f, "Input": values[f], "Koefisien (Rp)": float(coef),
                                   "Kontribusi (Rp)": float(coef * values[f])}
                                  for f, coef in zip(REG_FEATURES, models["linreg"].coef_)]]}
    if result["prediction"] is not None:
        features = pd.DataFrame([{**values, "HARGA": prediction}], columns=CLUSTER_FEATURES)
        z = models["scaler"].transform(features)
        label = int(models["kmeans"].predict(z)[0])
        result["segment"] = models["label_map"][label]
        result["pca"] = models["pca"].transform(z)[0].tolist()
    return result
