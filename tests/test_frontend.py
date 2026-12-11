from pathlib import Path
from fastapi.testclient import TestClient
from app.main import create_app


def test_frontend_assets_and_accessibility_structure(tmp_path: Path):
    client = TestClient(create_app(tmp_path / "m.joblib", tmp_path / "m.json"))
    html_res = client.get("/")
    assert html_res.status_code == 200
    html = html_res.text

    assert '<html lang="id">' in html
    assert "<header" in html
    assert "<main" in html
    assert "<footer" not in html
    assert html.count("<h1") == 1
    assert "<video" in html
    assert "<canvas" in html
    assert 'type="file"' in html
    assert 'aria-live="polite"' in html
    assert 'role="alert"' in html
    assert "Statistik RGB" in html
    assert "SVM" in html
    assert "Kamera Pemindai" not in html
    assert "Kamera aktif" not in html
    assert "Pengolahan Citra" not in html
    assert "glcm" not in html.lower()
    assert "login" not in html.lower()
    assert "/static/styles.css?v=2" in html
    assert "/static/app.js?v=2" in html

    css_res = client.get("/static/styles.css")
    assert css_res.status_code == 200
    assert "no-cache" in css_res.headers.get("cache-control", "")
    assert "aspect-ratio" in css_res.text
    assert "#0d6efd" in css_res.text
    assert "#9a4412" not in css_res.text

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200
    assert "/api/predict" in js_res.text
    assert "getUserMedia" in js_res.text
    assert "Kamera aktif" not in js_res.text


def test_frontend_js_guide_crop_rgb_labels_and_error_guards(tmp_path: Path):
    client = TestClient(create_app(tmp_path / "m.joblib", tmp_path / "m.json"))
    js = client.get("/static/app.js").text

    assert "0.56" in js
    assert "stopAutoScan" in js
    assert "AbortController" in js
    for name in ("R_mean", "R_std", "R_skew", "G_mean", "G_std", "G_skew", "B_mean", "B_std", "B_skew",
                 "area_ratio", "circularity", "aspect_ratio", "solidity"):
        assert name in js
    assert "glcm" not in js.lower()
    classify_body = js[js.index("async function classifyBlob"):]
    assert classify_body.index("if (!res.ok)") < classify_body.index("updatePreview(blob)")


def test_frontend_sample_histogram_charts_structure_and_accessibility(tmp_path: Path):
    client = TestClient(create_app(tmp_path / "m.joblib", tmp_path / "m.json"))
    html = client.get("/").text
    css = client.get("/static/styles.css").text
    js = client.get("/static/app.js").text

    assert 'href="#grafik-sampel"' in html
    assert 'id="grafik-sampel"' in html
    assert 'role="toolbar"' in html
    assert 'focusgroup="toolbar wrap"' in html
    for ch in ("rgb", "r", "g", "b"):
        assert f'data-channel="{ch}"' in html
    for scale in ("linear", "log"):
        assert f'data-scale="{scale}"' in html
    assert 'id="histogramBinRange"' in html
    assert 'min="0"' in html and 'max="255"' in html
    assert 'id="histogramGrid"' in html

    assert "container-type: inline-size" in css
    assert "@container" in css
    assert '[aria-pressed="true"]' in css
    assert "forced-colors: active" in css
    assert "@media (hover: hover)" in css
    assert "@media (prefers-reduced-motion: no-preference)" in css

    assert "/api/sample-histograms" in js
    assert "http://www.w3.org/2000/svg" in js
    assert "focusGroup" in js
    assert "Math.log10" in js

