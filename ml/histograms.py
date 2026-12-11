import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import cv2
import numpy as np
from ml.features import (
    COLOR_FEATURE_COUNT,
    COLOR_FEATURE_NAMES,
    WORK_SIZE,
    _normalize_bgr,
    extract_features,
)
from ml.train import discover_dataset

SAMPLES_PER_CLASS = 3
THUMB_SIZE = 256
VALID_MODES = {"representative", "random"}


def compute_rgb_histogram(image_bgr: np.ndarray) -> dict[str, list[int]]:
    bgr = _normalize_bgr(image_bgr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return {
        "r": np.bincount(rgb[:, :, 0].ravel(), minlength=256).tolist(),
        "g": np.bincount(rgb[:, :, 1].ravel(), minlength=256).tolist(),
        "b": np.bincount(rgb[:, :, 2].ravel(), minlength=256).tolist(),
    }


def _combined_curve(hist: dict[str, list[int]]) -> np.ndarray:
    return (
        np.asarray(hist["r"], dtype=np.float64)
        + np.asarray(hist["g"], dtype=np.float64)
        + np.asarray(hist["b"], dtype=np.float64)
    ) / 3.0


def _average_similarity(histograms: list[dict[str, list[int]]]) -> float:
    if len(histograms) < 2:
        return 1.0
    curves = [_combined_curve(h) for h in histograms]
    corrs: list[float] = []
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            a, b = curves[i], curves[j]
            sa, sb = float(a.std()), float(b.std())
            if sa < 1e-12 and sb < 1e-12:
                corrs.append(1.0)
            elif sa < 1e-12 or sb < 1e-12:
                corrs.append(0.0)
            else:
                corr = float(np.corrcoef(a, b)[0, 1])
                corrs.append(max(0.0, min(1.0, corr)))
    return round(float(np.mean(corrs)), 4)


def _sample_record(path: Path, data_dir: Path, img: np.ndarray, summary: dict[str, float]) -> dict:
    return {
        "filename": path.name,
        "relative_path": path.relative_to(data_dir).as_posix(),
        "histograms": compute_rgb_histogram(img),
        "stats": {name: summary[name] for name in COLOR_FEATURE_NAMES},
    }


def _pick_representative(
    cls_paths: list[Path], data_dir: Path, per_class: int
) -> list[dict]:
    records: list[tuple[Path, np.ndarray, dict[str, float]]] = []
    for path in cls_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        vec, summary, _ = extract_features(img)
        records.append((path, vec[:COLOR_FEATURE_COUNT], summary))

    if len(records) < per_class:
        raise ValueError(f"Kelas membutuhkan minimal {per_class} citra valid, hanya ditemukan {len(records)}.")

    matrix = np.vstack([r[1] for r in records])
    median = np.median(matrix, axis=0)
    iqr = np.percentile(matrix, 75, axis=0) - np.percentile(matrix, 25, axis=0)
    iqr[iqr < 1e-9] = 1.0
    dists = np.linalg.norm((matrix - median) / iqr, axis=1)

    ranked = sorted(
        range(len(records)),
        key=lambda idx: (float(dists[idx]), records[idx][0].name),
    )

    chosen: list[dict] = []
    for idx in ranked[:per_class]:
        path, _, summary = records[idx]
        img = cv2.imread(str(path))
        chosen.append(_sample_record(path, data_dir, img, summary))
    return chosen


def _pick_random(
    cls_paths: list[Path], data_dir: Path, per_class: int, rng: random.Random
) -> list[dict]:
    shuffled = list(cls_paths)
    rng.shuffle(shuffled)
    chosen: list[dict] = []
    for path in shuffled:
        img = cv2.imread(str(path))
        if img is None:
            continue
        _, summary, _ = extract_features(img)
        chosen.append(_sample_record(path, data_dir, img, summary))
        if len(chosen) == per_class:
            break

    if len(chosen) < per_class:
        raise ValueError(f"Kelas membutuhkan minimal {per_class} citra valid, hanya ditemukan {len(chosen)}.")
    return chosen


def select_class_samples(
    data_dir: Path,
    per_class: int = SAMPLES_PER_CLASS,
    mode: str = "representative",
    seed: int | None = None,
) -> dict:
    if mode not in VALID_MODES:
        raise ValueError(f"Parameter mode tidak valid: {mode!r}. Gunakan salah satu dari {sorted(VALID_MODES)}.")
    if per_class < 1:
        raise ValueError("Jumlah sampel per kelas harus minimal 1.")

    paths, labels, classes = discover_dataset(data_dir)
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path, label in zip(paths, labels):
        grouped[label].append(path)

    rng = random.Random(seed)
    class_entries: list[dict] = []
    for cls_name in classes:
        cls_paths = grouped[cls_name]
        if mode == "representative":
            samples = _pick_representative(cls_paths, data_dir, per_class)
        else:
            samples = _pick_random(cls_paths, data_dir, per_class, rng)
        class_entries.append({
            "name": cls_name,
            "similarity": _average_similarity([s["histograms"] for s in samples]),
            "samples": samples,
        })

    return {
        "mode": mode,
        "per_class": per_class,
        "image_size": WORK_SIZE,
        "pixel_count": WORK_SIZE * WORK_SIZE,
        "bins": 256,
        "classes": class_entries,
    }


def export_sample_histograms(
    data_dir: Path,
    json_path: Path,
    thumbs_dir: Path,
    per_class: int = SAMPLES_PER_CLASS,
) -> dict:
    payload = select_class_samples(data_dir, per_class=per_class, mode="representative")
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    for cls_entry in payload["classes"]:
        cls_name = cls_entry["name"]
        for idx, sample in enumerate(cls_entry["samples"], start=1):
            rel_path = sample.pop("relative_path")
            src = data_dir / rel_path
            img = cv2.imread(str(src))
            thumb = cv2.resize(img, (THUMB_SIZE, THUMB_SIZE), interpolation=cv2.INTER_AREA)
            thumb_name = f"{cls_name}-{idx}.jpg"
            cv2.imwrite(str(thumbs_dir / thumb_name), thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
            sample["image_url"] = f"/static/samples/{thumb_name}"

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Ekstrak histogram RGB 3 sampel per jenis kopi untuk visualisasi web.")
    parser.add_argument("--data-dir", type=Path, default=Path("archive"))
    parser.add_argument("--json-path", type=Path, default=Path("app/static/sample-histograms.json"))
    parser.add_argument("--thumbs-dir", type=Path, default=Path("app/static/samples"))
    parser.add_argument("--per-class", type=int, default=SAMPLES_PER_CLASS)
    args = parser.parse_args()

    payload = export_sample_histograms(args.data_dir, args.json_path, args.thumbs_dir, per_class=args.per_class)
    summary = {
        "mode": payload["mode"],
        "per_class": payload["per_class"],
        "classes": [
            {
                "name": c["name"],
                "similarity": c["similarity"],
                "samples": [s["filename"] for s in c["samples"]],
            }
            for c in payload["classes"]
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
