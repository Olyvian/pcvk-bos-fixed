import io
from pathlib import Path
import cv2
import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from app.main import create_app
from ml.features import FEATURE_NAMES


def _write_dummy_bundle(model_path: Path, metrics_path: Path, n_features: int = len(FEATURE_NAMES)) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, n_features))
    y = ["arabika"] * 4 + ["liberika"] * 4 + ["robusta"] * 4
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(SVC(kernel="linear", random_state=0), cv=2, ensemble=False)),
    ])
    pipe.fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipe,
            "classes": ["arabika", "liberika", "robusta"],
            "feature_names": FEATURE_NAMES[:n_features],
            "n_features": n_features,
            "best_model_name": "S1 (80:20 Linear) [warna]",
        },
        model_path,
    )
    metrics_path.write_text(
        '{"best_model": "S1 (80:20 Linear)", "accuracy": 0.9, "f1_macro": 0.9, "models": {}}',
        encoding="utf-8",
    )


def _encode_png_bytes() -> bytes:
    img = np.full((256, 256, 3), 240, dtype=np.uint8)
    cv2.ellipse(img, (128, 128), (30, 18), 0, 0, 360, (45, 65, 95), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_index_and_health_without_model(tmp_path: Path):
    client = TestClient(create_app(tmp_path / "missing.joblib", tmp_path / "missing.json"))
    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]

    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is False


def test_predict_without_model_returns_503(tmp_path: Path):
    client = TestClient(create_app(tmp_path / "missing.joblib", tmp_path / "missing.json"))
    res = client.post("/api/predict", files={"file": ("bean.png", _encode_png_bytes(), "image/png")})
    assert res.status_code == 503


def test_predict_valid_image_returns_probabilities_and_summary(tmp_path: Path):
    model_path = tmp_path / "coffee_model.joblib"
    metrics_path = tmp_path / "metrics.json"
    _write_dummy_bundle(model_path, metrics_path)
    client = TestClient(create_app(model_path, metrics_path))

    health = client.get("/api/health").json()
    assert health["model_loaded"] is True
    assert health["best_model_name"] == "S1 (80:20 Linear) [warna]"
    assert health["classes"] == ["arabika", "liberika", "robusta"]

    res = client.post("/api/predict", files={"file": ("bean.png", _encode_png_bytes(), "image/png")})
    assert res.status_code == 200
    payload = res.json()
    assert payload["predicted_class"] in {"arabika", "liberika", "robusta"}
    assert 0.0 <= payload["confidence"] <= 1.0
    assert abs(sum(payload["probabilities"].values()) - 1.0) < 1e-4
    assert payload["contour_detected"] is True
    assert payload["model_name"] == "S1 (80:20 Linear) [warna]"
    assert set(payload["feature_summary"].keys()) == set(FEATURE_NAMES)


def test_predict_uses_only_model_feature_count(tmp_path: Path):
    model_path = tmp_path / "coffee_model.joblib"
    metrics_path = tmp_path / "metrics.json"
    _write_dummy_bundle(model_path, metrics_path, n_features=9)
    client = TestClient(create_app(model_path, metrics_path))

    res = client.post("/api/predict", files={"file": ("bean.png", _encode_png_bytes(), "image/png")})
    assert res.status_code == 200
    assert res.json()["predicted_class"] in {"arabika", "liberika", "robusta"}


def test_predict_rejects_invalid_and_oversized_files(tmp_path: Path):
    model_path = tmp_path / "coffee_model.joblib"
    metrics_path = tmp_path / "metrics.json"
    _write_dummy_bundle(model_path, metrics_path)
    client = TestClient(create_app(model_path, metrics_path))

    bad_mime = client.post("/api/predict", files={"file": ("note.txt", b"hello", "text/plain")})
    assert bad_mime.status_code == 415

    empty_img = client.post("/api/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert empty_img.status_code == 400

    corrupt_img = client.post("/api/predict", files={"file": ("bad.jpg", b"not-a-jpeg", "image/jpeg")})
    assert corrupt_img.status_code == 400

    oversized = client.post(
        "/api/predict",
        files={"file": ("huge.jpg", io.BytesIO(b"x" * (10 * 1024 * 1024 + 1)), "image/jpeg")},
    )
    assert oversized.status_code == 413


def test_predict_uses_pipeline_classes_lazy_load_and_fallback_contour(tmp_path: Path):
    model_path = tmp_path / "coffee_model.joblib"
    metrics_path = tmp_path / "metrics.json"
    app_instance = create_app(model_path, metrics_path)
    client = TestClient(app_instance)

    assert client.get("/api/health").json()["model_loaded"] is False
    _write_dummy_bundle(model_path, metrics_path)
    bundle = joblib.load(model_path)
    bundle["classes"] = ["wrong_extra", "arabika", "liberika", "robusta"]
    joblib.dump(bundle, model_path)

    assert client.get("/api/health").json()["model_loaded"] is True
    assert client.get("/api/health").json()["classes"] == ["arabika", "liberika", "robusta"]

    blank = np.full((256, 256, 3), 240, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", blank)
    assert ok
    res = client.post(
        "/api/predict",
        files={"file": ("blank.jpg", buf.tobytes(), "application/octet-stream")},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["contour_detected"] is False
    assert list(payload["probabilities"].keys()) == ["arabika", "liberika", "robusta"]
    assert payload["predicted_class"] in {"arabika", "liberika", "robusta"}


def _write_mini_dataset(root: Path, per_class: int = 4) -> None:
    colors = {"arabika": (35, 65, 110), "liberika": (55, 85, 140), "robusta": (25, 40, 75)}
    for cls_name, bgr in colors.items():
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(per_class):
            img = np.full((128, 128, 3), 235, dtype=np.uint8)
            cv2.ellipse(img, (64, 64), (20, 12), idx * 15, 0, 360, bgr, -1)
            cv2.imwrite(str(cls_dir / f"{cls_name}_{idx + 1}.jpg"), img)


def test_sample_histograms_serves_precomputed_and_random_modes(tmp_path: Path):
    data_dir = tmp_path / "archive"
    _write_mini_dataset(data_dir, per_class=4)
    hist_path = tmp_path / "sample-histograms.json"
    hist_path.write_text(
        '{"mode":"representative","per_class":3,"image_size":256,"pixel_count":65536,"bins":256,"classes":['
        '{"name":"arabika","similarity":0.99,"samples":[{"filename":"a1.jpg","image_url":"/static/samples/arabika-1.jpg","histograms":{"r":[0],"g":[0],"b":[0]},"stats":{"R_mean":230.0}}]}'
        "]}",
        encoding="utf-8",
    )

    client = TestClient(
        create_app(
            tmp_path / "missing.joblib",
            tmp_path / "missing.json",
            data_dir=data_dir,
            histograms_path=hist_path,
        )
    )

    rep_res = client.get("/api/sample-histograms")
    assert rep_res.status_code == 200
    rep = rep_res.json()
    assert rep["mode"] == "representative"
    assert rep["random_available"] is True
    assert rep["classes"][0]["name"] == "arabika"

    rnd_res = client.get("/api/sample-histograms?mode=random&seed=5")
    assert rnd_res.status_code == 200
    rnd = rnd_res.json()
    assert rnd["mode"] == "random"
    assert rnd["random_available"] is True
    assert [c["name"] for c in rnd["classes"]] == ["arabika", "liberika", "robusta"]
    for cls_entry in rnd["classes"]:
        assert len(cls_entry["samples"]) == 3
        for sample in cls_entry["samples"]:
            assert len(sample["histograms"]["r"]) == 256
            assert sample["image_url"].startswith("/api/dataset-image/")

    img_url = rnd["classes"][0]["samples"][0]["image_url"]
    img_res = client.get(img_url)
    assert img_res.status_code == 200
    assert img_res.headers["content-type"].startswith("image/")

    bad_mode = client.get("/api/sample-histograms?mode=other")
    assert bad_mode.status_code == 400


def test_sample_histograms_without_dataset_and_path_traversal_guard(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    data_dir = tmp_path / "archive"
    data_dir.mkdir()

    client = TestClient(
        create_app(
            tmp_path / "missing.joblib",
            tmp_path / "missing.json",
            data_dir=tmp_path / "no-such-dir",
            histograms_path=tmp_path / "missing-hist.json",
        )
    )
    assert client.get("/api/sample-histograms").status_code == 503
    assert client.get("/api/sample-histograms?mode=random").status_code == 503

    client_with_dir = TestClient(
        create_app(
            tmp_path / "missing.joblib",
            tmp_path / "missing.json",
            data_dir=data_dir,
            histograms_path=tmp_path / "missing-hist.json",
        )
    )
    assert client_with_dir.get("/api/dataset-image/../secret.txt").status_code == 404
    assert client_with_dir.get("/api/dataset-image/%2e%2e/secret.txt").status_code == 404

