"""Pelatihan terpisah dari aplikasi; parameter persis sesuai laporan."""
from typing import Any

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data import CLUSTER_FEATURES, REG_FEATURES, SEGMENTS


def train_models(data: pd.DataFrame) -> dict[str, Any]:
    """Fit scaler/K-Means pada seluruh B dan regresi pada 805 data latih."""
    scaler = StandardScaler()
    z = scaler.fit_transform(data[CLUSTER_FEATURES])
    candidates, sweep = {}, []
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(z)
        candidates[k] = model
        sweep.append({"k": k, "Inertia": float(model.inertia_),
                      "Silhouette": float(silhouette_score(z, model.labels_))})
    kmeans = candidates[3]
    ranked = (data.assign(raw_label=kmeans.labels_).groupby("raw_label")["HARGA"]
              .mean().sort_values().index.tolist())
    label_map = dict(zip(ranked, SEGMENTS))
    segments = pd.Series(kmeans.labels_, index=data.index).map(label_map)
    x_train, x_test, y_train, y_test = train_test_split(
        data[REG_FEATURES], data.HARGA, test_size=0.2, random_state=42)
    linreg = LinearRegression().fit(x_train, y_train)
    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(z)
    return {"scaler": scaler, "kmeans": kmeans, "linreg": linreg, "pca": pca,
            "label_map": label_map, "segments": segments, "sweep": sweep,
            "coordinates": coordinates, "train_indices": x_train.index,
            "test_indices": x_test.index, "x_train": x_train, "x_test": x_test,
            "y_train": y_train, "y_test": y_test}
