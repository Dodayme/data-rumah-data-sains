"""Verifikasi tahap data sebelum pelatihan."""
import hashlib
import json

import pandas as pd

from src.data import CLUSTER_FEATURES, RAW, ROOT, build_dataset_b


def test_cleaning() -> None:
    data = build_dataset_b()
    assert len(data) == 1007
    assert not data.NO.isin([276, 284, 1008]).any()
    assert data.duplicated(subset=CLUSTER_FEATURES).sum() == 41
    assert not data.duplicated(subset=["NAMA RUMAH", *CLUSTER_FEATURES]).any()
    pd.testing.assert_series_equal(data.HARGA_PER_M2_LT, (data.HARGA / data.LT).rename("HARGA_PER_M2_LT"))
    flags = pd.read_excel(RAW / "Data_Rumah_Cleaning_1010.xlsx", sheet_name="Data")
    outlier = flags[["OUT_HARGA", "OUT_LB", "OUT_LT", "OUT_PM2"]].notna().any(axis=1)
    assert data.NO.isin(flags.loc[outlier, "NO"]).sum() == 138


def test_source_hashes() -> None:
    manifest = json.loads((ROOT / "docs/integritas_sumber.json").read_text(encoding="utf-8-sig"))
    for entry in manifest:
        path = ROOT.parent / entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest().upper() == entry["sha256"]
