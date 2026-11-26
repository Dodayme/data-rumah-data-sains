"""Buka beranda/empat halaman dan uji alur input melalui Streamlit AppTest."""
import pytest

from src.data import ROOT


def open_page(page: str):
    """Mulai dari entrypoint agar halaman multipage terdaftar."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert not app.error, "Artefak belum lengkap: jalankan python train.py."
    if page != "app.py":
        app.switch_page(page).run()
    assert not app.exception
    assert not app.error
    return app


@pytest.mark.parametrize("page", ["app.py", "pages/1_Prediksi_Harga.py", "pages/2_Segmen_Rumah.py",
                                  "pages/3_Dashboard_EDA.py", "pages/4_Evaluasi_Model.py"])
def test_semua_halaman(page: str) -> None:
    app = open_page(page)
    assert len(app.title) >= 1


@pytest.mark.parametrize("page, counts", [
    ("pages/1_Prediksi_Harga.py", {"Total data": "1.007", "Data latih": "805", "Data uji prediksi": "202"}),
    ("pages/2_Segmen_Rumah.py", {"Total data K-Means": "1.007"}),
])
def test_jumlah_data_dan_form_estimasi(page: str, counts: dict[str, str]) -> None:
    app = open_page(page)
    assert {item.label: item.value for item in app.metric} == counts
    assert len(app.number_input) == 5
    assert not app.text_input
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any("Segmen estimasi" in item.value for item in app.info)
    assert any(item.label == "Estimasi harga" for item in app.metric)


def test_jumlah_data_kmeans_di_evaluasi() -> None:
    app = open_page("pages/4_Evaluasi_Model.py")
    assert any("Total data K-Means 1.007 rumah" in item.value for item in app.caption)


def test_prediksi_negatif() -> None:
    app = open_page("pages/1_Prediksi_Harga.py")
    for f, v in {"LB": 40, "LT": 25, "KT": 2, "KM": 1, "GRS": 0}.items():
        app.number_input(key=f"prediction_{f}").set_value(v)
    app.button[0].click().run()
    assert not app.exception
    assert any("di luar jangkauan model yang andal" in w.value for w in app.warning)
    assert not any(m.label == "Estimasi harga" for m in app.metric)
    assert not any("Segmen estimasi" in item.value for item in app.info)
