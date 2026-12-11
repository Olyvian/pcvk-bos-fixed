import json
from pathlib import Path
from urllib.parse import quote
import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
from ml.features import extract_features
from ml.histograms import SAMPLES_PER_CLASS, VALID_MODES, select_class_samples

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DEFAULT_MODEL_PATH = Path("artifacts/coffee_model.joblib")
DEFAULT_METRICS_PATH = Path("artifacts/metrics.json")
DEFAULT_DATA_DIR = Path("archive")
DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _read_artifacts(model_path: Path, metrics_path: Path) -> tuple[dict | None, dict | None]:
    bundle = joblib.load(model_path) if model_path.is_file() else None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None
    return bundle, metrics


def _is_valid_image_upload(file: UploadFile) -> bool:
    ctype = (file.content_type or "").lower().split(";")[0].strip()
    if ctype in ALLOWED_CONTENT_TYPES:
        return True
    suffix = Path(file.filename or "").suffix.lower()
    return ctype in {"", "application/octet-stream"} and suffix in ALLOWED_SUFFIXES


def _resolve_classes(loaded: dict) -> list[str]:
    pipeline = loaded.get("pipeline")
    pipeline_classes = getattr(pipeline, "classes_", None)
    if pipeline_classes is not None:
        return [str(c) for c in pipeline_classes]
    return [str(c) for c in loaded.get("classes", [])]


def _has_live_dataset(data_dir: Path) -> bool:
    if not data_dir.is_dir():
        return False
    class_dirs = 0
    for child in data_dir.iterdir():
        if child.name.startswith(".") or not child.is_dir():
            continue
        if any(p.is_file() and p.suffix.lower() in ALLOWED_SUFFIXES for p in child.rglob("*")):
            class_dirs += 1
            if class_dirs >= 2:
                return True
    return False


def _attach_dataset_urls(payload: dict) -> dict:
    for cls_entry in payload.get("classes", []):
        for sample in cls_entry.get("samples", []):
            rel = sample.pop("relative_path", None)
            if rel:
                sample["image_url"] = f"/api/dataset-image/{quote(rel, safe='/')}"
    return payload


def create_app(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    static_dir: Path = DEFAULT_STATIC_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    histograms_path: Path | None = None,
) -> FastAPI:
    api = FastAPI(title="Klasifikasi Jenis Biji Kopi", version="0.1.0")
    bundle, metrics = _read_artifacts(model_path, metrics_path)
    state = {"bundle": bundle, "metrics": metrics}
    resolved_histograms_path = histograms_path if histograms_path is not None else static_dir / "sample-histograms.json"

    def _ensure_loaded() -> dict | None:
        if state["bundle"] is None and model_path.is_file():
            state["bundle"], state["metrics"] = _read_artifacts(model_path, metrics_path)
        return state["bundle"]

    if static_dir.is_dir():
        api.mount("/static", StaticFiles(directory=static_dir), name="static")

    @api.middleware("http")
    async def no_cache_frontend(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @api.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @api.get("/api/health")
    def health() -> dict:
        loaded = _ensure_loaded()
        if loaded is None:
            return {
                "status": "ok",
                "model_loaded": False,
                "best_model_name": None,
                "classes": [],
                "metrics": None,
            }
        return {
            "status": "ok",
            "model_loaded": True,
            "best_model_name": loaded.get("best_model_name"),
            "classes": _resolve_classes(loaded),
            "metrics": state["metrics"],
        }

    @api.post("/api/predict")
    async def predict(file: UploadFile = File(...)) -> dict:
        loaded = _ensure_loaded()
        if loaded is None:
            raise HTTPException(status_code=503, detail="Model belum tersedia. Jalankan pelatihan terlebih dahulu.")

        if not _is_valid_image_upload(file):
            raise HTTPException(status_code=415, detail="Format file harus berupa gambar (JPG, PNG, WEBP, atau BMP).")

        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Ukuran gambar melebihi batas 10 MB.")
        if not raw:
            raise HTTPException(status_code=400, detail="File gambar kosong.")

        image_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="File gambar tidak dapat dibaca atau rusak.")

        features, summary, contour_detected = extract_features(image_bgr)
        pipeline = loaded["pipeline"]
        classes = _resolve_classes(loaded)
        n_features = loaded.get("n_features", len(features))
        probs = pipeline.predict_proba(features[:n_features].reshape(1, -1))[0]

        best_idx = int(np.argmax(probs))
        probabilities = {cls_name: round(float(prob), 4) for cls_name, prob in zip(classes, probs)}
        return {
            "predicted_class": classes[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": probabilities,
            "contour_detected": contour_detected,
            "feature_summary": summary,
            "model_name": loaded.get("best_model_name"),
        }

    @api.get("/api/sample-histograms")
    def sample_histograms(mode: str = "representative", seed: int | None = None) -> dict:
        if mode not in VALID_MODES:
            raise HTTPException(status_code=400, detail="Parameter mode harus 'representative' atau 'random'.")

        random_available = _has_live_dataset(data_dir)
        if mode == "representative":
            if resolved_histograms_path.is_file():
                data = json.loads(resolved_histograms_path.read_text(encoding="utf-8"))
                data["random_available"] = random_available
                return data
            if random_available:
                try:
                    data = _attach_dataset_urls(
                        select_class_samples(data_dir, per_class=SAMPLES_PER_CLASS, mode="representative")
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=503, detail=str(exc)) from exc
                data["random_available"] = True
                return data
            raise HTTPException(status_code=503, detail="Data histogram sampel belum tersedia.")

        if not random_available:
            raise HTTPException(status_code=503, detail="Dataset lokal tidak tersedia untuk pengambilan sampel acak.")
        try:
            data = _attach_dataset_urls(
                select_class_samples(data_dir, per_class=SAMPLES_PER_CLASS, mode="random", seed=seed)
            )
        except ValueError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        data["random_available"] = True
        return data

    @api.get("/api/dataset-image/{rel_path:path}")
    def dataset_image(rel_path: str) -> FileResponse:
        if not data_dir.is_dir():
            raise HTTPException(status_code=404, detail="Gambar sampel tidak ditemukan.")
        root = data_dir.resolve()
        target = (root / rel_path).resolve()
        if (
            not target.is_relative_to(root)
            or not target.is_file()
            or target.suffix.lower() not in ALLOWED_SUFFIXES
            or any(part.startswith(".") for part in target.relative_to(root).parts)
        ):
            raise HTTPException(status_code=404, detail="Gambar sampel tidak ditemukan.")
        return FileResponse(target)

    return api


app = create_app()
