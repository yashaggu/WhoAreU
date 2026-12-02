"""Fusion, thresholding, post-processing, metrics and image distortions.

Conventions:
* suspicion maps are float arrays in [0, 1];
* binary masks are uint8 arrays with values {0, 1};
* ground-truth masks may be any numeric array, a pixel is tampered when > 0.
"""
from __future__ import annotations

import io
from functools import partial
from typing import Callable, Dict, Iterable, Mapping, Optional, Sequence

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

DEFAULT_THRESHOLD = 0.5
MORPH_KERNEL_SIZE = 7
OTSU_LEVELS = 255.0
METRIC_NAMES = ('Precision', 'Recall', 'F1-Score', 'IoU')
BINARIZE_METHODS = ('otsu', 'fixed')


def fuse_maps(maps: Mapping[str, np.ndarray], weights: Optional[Mapping[str, float]] = None) -> np.ndarray:
    """Weighted average of suspicion maps, clipped to [0, 1].

    Weights are normalised to sum to 1. Keys in ``weights`` that are not in
    ``maps`` raise ``KeyError``; maps without a weight contribute 0. With
    ``weights=None`` all maps get equal weight.
    """
    if not maps:
        raise ValueError("maps must contain at least one suspicion map")

    shapes = {arr.shape for arr in maps.values()}
    if len(shapes) != 1:
        raise ValueError(f"All maps must share one shape, got {sorted(shapes)}")

    if weights is None:
        norm = {key: 1.0 / len(maps) for key in maps}
    else:
        unknown = set(weights) - set(maps)
        if unknown:
            raise KeyError(f"Weights given for unknown maps: {sorted(unknown)}")
        total = float(sum(weights.values()))
        if total <= 0.0:
            raise ValueError("Weights must have a positive sum")
        norm = {key: float(weights.get(key, 0.0)) / total for key in maps}

    fused = np.zeros(next(iter(shapes)), dtype=np.float32)
    for key, arr in maps.items():
        if norm[key] != 0.0:
            fused += np.float32(norm[key]) * arr.astype(np.float32, copy=False)
    return np.clip(fused, 0.0, 1.0)


def binarize(pred_map: np.ndarray, method: str = 'otsu', threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Threshold a [0, 1] map into a uint8 {0, 1} mask.

    ``method='otsu'`` ignores ``threshold``; it quantises the map to 8 bits and
    uses OpenCV's Otsu threshold. ``method='fixed'`` keeps pixels ``>= threshold``.
    """
    if method == 'otsu':
        levels = np.clip(pred_map * OTSU_LEVELS, 0, OTSU_LEVELS).astype(np.uint8)
        _, binary = cv2.threshold(levels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return (binary > 0).astype(np.uint8)
    if method == 'fixed':
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        return (pred_map >= threshold).astype(np.uint8)
    raise ValueError(f"Unknown binarize method '{method}'. Valid: {BINARIZE_METHODS}")


def post_process_mask(pred_binary: np.ndarray, kernel_size: int = MORPH_KERNEL_SIZE) -> np.ndarray:
    """Morphological opening (removes speckles) then closing (fills gaps).

    Returns a uint8 {0, 1} mask.
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = (np.asarray(pred_binary) > 0).astype(np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return (cleaned > 0).astype(np.uint8)


# Metrics
def _safe_ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def compute_metrics(pred_binary: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """Pixel-level Precision, Recall, F1 and IoU. Empty denominators give 0.0."""
    pred = np.asarray(pred_binary) > 0
    gt = np.asarray(gt_mask) > 0
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: prediction {pred.shape} vs ground truth {gt.shape}")

    tp = float(np.count_nonzero(pred & gt))
    fp = float(np.count_nonzero(pred & ~gt))
    fn = float(np.count_nonzero(~pred & gt))

    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    iou = _safe_ratio(tp, tp + fp + fn)
    return {'Precision': precision, 'Recall': recall, 'F1-Score': f1, 'IoU': iou}


def compute_metrics_otsu(pred_map: np.ndarray, gt_mask: np.ndarray, apply_post: bool = False) -> Dict[str, float]:
    """Backwards-compatible wrapper: Otsu binarization, optional post-processing, metrics."""
    binary = binarize(pred_map, method='otsu')
    if apply_post:
        binary = post_process_mask(binary)
    return compute_metrics(binary, gt_mask)


def pixel_roc_auc(pred_map: np.ndarray, gt_mask: np.ndarray) -> float:
    """Threshold-free pixel ROC-AUC. Returns NaN when the ground truth has one class."""
    gt = (np.asarray(gt_mask) > 0).ravel()
    if gt.all() or not gt.any():
        return float('nan')
    return float(roc_auc_score(gt.astype(np.uint8), np.asarray(pred_map, dtype=np.float32).ravel()))


def f1_at_threshold(pred_map: np.ndarray, gt_mask: np.ndarray, threshold: float) -> float:
    """Pixel F1 of ``pred_map >= threshold`` against ``gt_mask``."""
    return compute_metrics(binarize(pred_map, 'fixed', threshold), gt_mask)['F1-Score']


def image_forgery_score(fused_map: np.ndarray, pixel_threshold: float) -> float:
    """Image-level score: fraction of pixels whose fused value is >= ``pixel_threshold``."""
    return float(np.mean(np.asarray(fused_map) >= pixel_threshold))


# ----------------------------------------------------------------------------
# Image distortions (pure functions on BGR uint8 arrays)
# ----------------------------------------------------------------------------

BLUR_DEFAULT_KSIZE = 5
SCALE_DEFAULT = 0.5
JPEG_DEFAULT_QUALITY = 70
NOISE_DEFAULT_SIGMA = 5.0
NOISE_DEFAULT_SEED = 0


def gaussian_blur(img_bgr: np.ndarray, ksize: int = BLUR_DEFAULT_KSIZE) -> np.ndarray:
    """Gaussian blur with an odd kernel size."""
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError(f"ksize must be a positive odd integer, got {ksize}")
    return cv2.GaussianBlur(img_bgr, (ksize, ksize), 0)


def scale_down_up(img_bgr: np.ndarray, scale: float = SCALE_DEFAULT) -> np.ndarray:
    """Downscale by ``scale`` then upscale back to the original size (linear interpolation)."""
    if not 0.0 < scale <= 1.0:
        raise ValueError(f"scale must be in (0, 1], got {scale}")
    h, w = img_bgr.shape[:2]
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    down = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg_compression(img_bgr: np.ndarray, quality: int = JPEG_DEFAULT_QUALITY) -> np.ndarray:
    """JPEG re-encode in memory (io.BytesIO) and decode back to BGR."""
    if not 1 <= quality <= 100:
        raise ValueError(f"quality must be in [1, 100], got {quality}")
    rgb = Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1]))
    buffer = io.BytesIO()
    rgb.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    decoded = np.asarray(Image.open(buffer).convert('RGB'))
    return np.ascontiguousarray(decoded[:, :, ::-1])


def additive_gaussian_noise(
    img_bgr: np.ndarray,
    sigma: float = NOISE_DEFAULT_SIGMA,
    seed: Optional[int] = NOISE_DEFAULT_SEED,
) -> np.ndarray:
    """Add zero-mean Gaussian noise with std ``sigma`` (pixel units), clipped to uint8.

    A fixed ``seed`` makes the distortion deterministic.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    rng = np.random.default_rng(seed)
    noisy = img_bgr.astype(np.float32) + rng.normal(0.0, sigma, size=img_bgr.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def identity(img_bgr: np.ndarray) -> np.ndarray:
    """No-op distortion used for the 'clean' condition."""
    return img_bgr


DISTORTIONS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    'clean': identity,
    'blur_5': partial(gaussian_blur, ksize=5),
    'scale_0.5': partial(scale_down_up, scale=0.5),
    'jpeg_70': partial(jpeg_compression, quality=70),
    'noise_5': partial(additive_gaussian_noise, sigma=5.0, seed=NOISE_DEFAULT_SEED),
}


def apply_distortion(img_bgr: np.ndarray, name: str) -> np.ndarray:
    """Apply a registry distortion by name."""
    if name not in DISTORTIONS:
        raise KeyError(f"Unknown distortion '{name}'. Valid: {sorted(DISTORTIONS)}")
    return DISTORTIONS[name](img_bgr)



def classify_per_detector(
    detector_maps: dict[str, np.ndarray],
    pixel_th: float = 0.25,
    min_area_frac: float = 0.005,
    p99_th: float = 0.60,
    custom_thresholds: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, dict]:
    """Classify an image as 'Forged' or 'Authentic' for each detector map.

    custom_thresholds: optional dict mapping detector_name -> (pixel_th,
    min_area_frac)
    """
    results = {}
    for name, m in detector_maps.items():
        arr = np.asarray(m, dtype=np.float32)
        p_th, a_th = (
            custom_thresholds.get(name, (pixel_th, min_area_frac))
            if custom_thresholds
            else (pixel_th, min_area_frac)
        )

        active_frac = float(np.mean(arr >= p_th))
        p99 = float(np.percentile(arr, 99))
        mean_val = float(np.mean(arr))

        is_forged = (active_frac >= a_th) or (p99 >= p99_th)
        results[name] = {
            "verdict": "Forged" if is_forged else "Authentic",
            "active_frac": active_frac,
            "p99": p99,
            "mean": mean_val,
            "pixel_th": p_th,
            "area_th": a_th,
        }
    return results


def print_detector_verdicts(verdicts: dict[str, dict]) -> None:
    print(f"{'Detector':<18} {'Verdict':<11} {'Active%':>9} {'p99':>8} {'Mean':>8}")
    print("-" * 60)
    for name, info in verdicts.items():
        print(
            f"{name:<18} {info['verdict']:<11} "
            f"{info['active_frac'] * 100:>8.2f}% "
            f"{info['p99']:>8.3f} "
            f"{info['mean']:>8.4f}"
        )


class RobustnessTester:
    """Thin wrapper that produces distorted copies of one BGR image."""

    def __init__(self, img_bgr: np.ndarray) -> None:
        self.original_image = img_bgr

    def generate_test_suite(self, names: Optional[Iterable[str]] = None) -> Dict[str, np.ndarray]:
        """Return ``{name: distorted_image}`` for the given registry names (default: all)."""
        selected = list(DISTORTIONS) if names is None else list(names)
        return {name: apply_distortion(self.original_image, name) for name in selected}
