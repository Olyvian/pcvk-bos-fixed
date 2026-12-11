import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from ml.features import WORK_SIZE
from ml.histograms import (
    compute_rgb_histogram,
    export_sample_histograms,
    select_class_samples,
)


def _make_dataset(root: Path, per_class: int = 5) -> None:
    specs = {
        "arabika": (40, 65, 115),
        "liberika": (55, 85, 145),
        "robusta": (25, 40, 75),
    }
    rng = np.random.default_rng(123)
    for cls_name, bgr in specs.items():
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(per_class):
            img = np.full((256, 256, 3), 235, dtype=np.uint8)
            jitter = rng.integers(-4, 5, size=3)
            bean_color = tuple(int(np.clip(bgr[i] + jitter[i], 0, 255)) for i in range(3))
            cv2.ellipse(img, (128, 128), (30, 18), idx * 12, 0, 360, bean_color, -1)
            cv2.imwrite(str(cls_dir / f"{cls_name}_{idx + 1}.jpg"), img)


def test_compute_rgb_histogram_returns_256_bins_per_channel():
    # OpenCV BGR: B=10, G=50, R=200
    img = np.full((128, 128, 3), (10, 50, 200), dtype=np.uint8)
    hist = compute_rgb_histogram(img)

    assert set(hist.keys()) == {"r", "g", "b"}
    expected_pixels = WORK_SIZE * WORK_SIZE
    for channel in ("r", "g", "b"):
        assert len(hist[channel]) == 256
        assert sum(hist[channel]) == expected_pixels
        assert all(isinstance(v, int) and v >= 0 for v in hist[channel])

    assert hist["r"][200] == expected_pixels
    assert hist["g"][50] == expected_pixels
    assert hist["b"][10] == expected_pixels


def test_compute_rgb_histogram_rejects_empty_image():
    with pytest.raises(ValueError):
        compute_rgb_histogram(np.empty((0, 0, 3), dtype=np.uint8))


def test_select_class_samples_representative_and_deterministic(tmp_path: Path):
    _make_dataset(tmp_path, per_class=5)

    first = select_class_samples(tmp_path, per_class=3, mode="representative")
    second = select_class_samples(tmp_path, per_class=3, mode="representative")

    assert first == second
    assert first["mode"] == "representative"
    assert first["per_class"] == 3
    assert first["bins"] == 256
    assert first["pixel_count"] == WORK_SIZE * WORK_SIZE
    assert [c["name"] for c in first["classes"]] == ["arabika", "liberika", "robusta"]

    for cls_entry in first["classes"]:
        assert len(cls_entry["samples"]) == 3
        assert 0.0 <= cls_entry["similarity"] <= 1.0
        filenames = [s["filename"] for s in cls_entry["samples"]]
        assert len(set(filenames)) == 3
        for sample in cls_entry["samples"]:
            assert set(sample["histograms"].keys()) == {"r", "g", "b"}
            assert len(sample["histograms"]["r"]) == 256
            assert sum(sample["histograms"]["r"]) == WORK_SIZE * WORK_SIZE
            assert {"R_mean", "G_mean", "B_mean"}.issubset(sample["stats"].keys())


def test_select_class_samples_random_mode_skips_corrupt_and_respects_seed(tmp_path: Path):
    _make_dataset(tmp_path, per_class=5)
    (tmp_path / "arabika" / "arabika_1.jpg").write_bytes(b"broken")

    res_a = select_class_samples(tmp_path, per_class=3, mode="random", seed=7)
    res_b = select_class_samples(tmp_path, per_class=3, mode="random", seed=7)

    assert res_a == res_b
    assert res_a["mode"] == "random"
    arabika_samples = next(c for c in res_a["classes"] if c["name"] == "arabika")["samples"]
    assert len(arabika_samples) == 3
    assert "arabika_1.jpg" not in {s["filename"] for s in arabika_samples}


def test_select_class_samples_validates_mode_and_minimum_images(tmp_path: Path):
    _make_dataset(tmp_path, per_class=2)
    with pytest.raises(ValueError, match="mode"):
        select_class_samples(tmp_path, per_class=2, mode="invalid")
    with pytest.raises(ValueError):
        select_class_samples(tmp_path, per_class=3, mode="representative")


def test_export_sample_histograms_writes_json_and_thumbnails(tmp_path: Path):
    data_dir = tmp_path / "dataset"
    _make_dataset(data_dir, per_class=4)
    json_path = tmp_path / "static" / "sample-histograms.json"
    thumbs_dir = tmp_path / "static" / "samples"

    payload = export_sample_histograms(data_dir, json_path, thumbs_dir, per_class=3)

    assert json_path.is_file()
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved == payload
    assert len(saved["classes"]) == 3
    for cls_entry in saved["classes"]:
        assert len(cls_entry["samples"]) == 3
        for idx, sample in enumerate(cls_entry["samples"], start=1):
            expected_url = f"/static/samples/{cls_entry['name']}-{idx}.jpg"
            assert sample["image_url"] == expected_url
            assert "relative_path" not in sample
            thumb_file = thumbs_dir / f"{cls_entry['name']}-{idx}.jpg"
            assert thumb_file.is_file()
            decoded = cv2.imread(str(thumb_file))
            assert decoded is not None
