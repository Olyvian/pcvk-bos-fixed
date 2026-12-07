import cv2
import numpy as np

WORK_SIZE = 256
MIN_AREA_RATIO = 0.0015
MAX_AREA_RATIO = 0.90

COLOR_FEATURE_NAMES: list[str] = [
    "R_mean",
    "R_std",
    "R_skew",
    "G_mean",
    "G_std",
    "G_skew",
    "B_mean",
    "B_std",
    "B_skew",
]

SHAPE_FEATURE_NAMES: list[str] = [
    "area_ratio",
    "circularity",
    "aspect_ratio",
    "solidity",
]

FEATURE_NAMES: list[str] = COLOR_FEATURE_NAMES + SHAPE_FEATURE_NAMES
COLOR_FEATURE_COUNT = len(COLOR_FEATURE_NAMES)


def _to_bgr(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("Citra tidak boleh kosong.")
    if image_bgr.ndim == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    if image_bgr.ndim == 3 and image_bgr.shape[2] == 3:
        return image_bgr
    if image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
    raise ValueError("Format dimensi citra tidak didukung.")


def _normalize_bgr(image_bgr: np.ndarray) -> np.ndarray:
    bgr = _to_bgr(image_bgr)
    return cv2.resize(bgr, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_AREA)


def _largest_contour(gray: np.ndarray) -> np.ndarray | None:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    margin = 6
    border_pixels = np.concatenate([
        thresh[:margin, :].ravel(),
        thresh[-margin:, :].ravel(),
        thresh[:, :margin].ravel(),
        thresh[:, -margin:].ravel(),
    ])
    if float(border_pixels.mean()) > 127.0:
        thresh = cv2.bitwise_not(thresh)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _detect_object(gray: np.ndarray) -> bool:
    if float(gray.std()) < 2.0:
        return False

    size = gray.shape[0]
    largest = _largest_contour(gray)
    if largest is None:
        return False

    area_ratio = cv2.contourArea(largest) / float(size * size)
    if not (MIN_AREA_RATIO <= area_ratio <= MAX_AREA_RATIO):
        return False

    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.drawContours(mask, [largest], -1, 255, -1)
    fg_pixels = gray[mask > 0]
    bg_pixels = gray[mask == 0]
    if fg_pixels.size == 0 or bg_pixels.size == 0:
        return False
    return abs(float(fg_pixels.mean()) - float(bg_pixels.mean())) >= 15.0


def _channel_stats(channel: np.ndarray) -> tuple[float, float, float]:
    vals = channel.ravel().astype(np.float64)
    n = float(vals.size)
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if n > 1.0 else 0.0
    if std < 1e-9 or n < 3.0:
        return mean, std, 0.0
    skew = float((n / ((n - 1.0) * (n - 2.0))) * np.sum(((vals - mean) / std) ** 3))
    return mean, std, skew


def _shape_features(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(_to_bgr(image_bgr), cv2.COLOR_BGR2GRAY)
    contour = _largest_contour(gray)
    if contour is None:
        return np.zeros(len(SHAPE_FEATURE_NAMES), dtype=np.float64)

    area = float(cv2.contourArea(contour))
    if area <= 0.0:
        return np.zeros(len(SHAPE_FEATURE_NAMES), dtype=np.float64)

    h, w = gray.shape
    perimeter = float(cv2.arcLength(contour, True))
    circularity = min(1.0, 4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0

    _, (rect_w, rect_h), _ = cv2.minAreaRect(contour)
    short_side = min(rect_w, rect_h)
    aspect_ratio = max(rect_w, rect_h) / short_side if short_side > 0 else 0.0

    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = min(1.0, area / hull_area) if hull_area > 0 else 0.0

    return np.array([area / float(h * w), circularity, aspect_ratio, solidity], dtype=np.float64)


def extract_features(image_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, float], bool]:
    bgr = _normalize_bgr(image_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detected = _detect_object(gray)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raw_feats: list[float] = []
    for ch in range(3):
        raw_feats.extend(_channel_stats(rgb[:, :, ch]))

    shape_feats = _shape_features(image_bgr) if detected else np.zeros(len(SHAPE_FEATURE_NAMES), dtype=np.float64)
    vector = np.nan_to_num(
        np.concatenate([np.array(raw_feats, dtype=np.float64), shape_feats]),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    summary = {name: round(float(val), 3) for name, val in zip(FEATURE_NAMES, vector)}
    return vector, summary, detected
