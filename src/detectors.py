"""Classical image-forgery detectors.

Every ``run_*`` / ``detect_*`` method returns an HxW float32 suspicion map in
[0, 1]. Images are BGR uint8 arrays (OpenCV convention). No temporary files are
written anywhere: ELA re-encodes the image in memory through ``io.BytesIO``.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance

METHODS: Tuple[str, ...] = (
    'ela',
    'noise',
    'gradient',
    'copy_move_block',
    'copy_move_sift',
)

# Constants that are not user-tunable (see DetectorConfig for the tunables).
NOISE_GAUSSIAN_KSIZE = 5
SOBEL_KSIZE = 3
DCT_KEEP = 4
SIFT_LINE_THICKNESS = 3
ELA_MAX_VALUE = 255.0
KNN_NEIGHBOURS = 2
GRAY_MAX = 255.0

# Which DetectorConfig fields influence each method's output (used for cache keys).
METHOD_CONFIG_FIELDS: Dict[str, Tuple[str, ...]] = {
    'ela': ('ela_quality',),
    'noise': ('noise_block_size',),
    'gradient': (),
    'copy_move_block': ('block_size', 'block_step', 'block_match_atol', 'block_shift_thresh'),
    'copy_move_sift': ('sift_ratio', 'sift_min_dist', 'sift_dilate'),
}

# Bump a method's version when its algorithm changes, so cached maps are recomputed.
METHOD_VERSIONS: Dict[str, int] = {
    'ela': 1,
    'noise': 1,
    'gradient': 1,
    'copy_move_block': 1,
    'copy_move_sift': 2,   # v2: self-match excluded before the ratio test
}


@dataclass(frozen=True)
class DetectorConfig:
    """Tunable parameters for the detectors."""

    ela_quality: int = 90
    noise_block_size: int = 64
    block_size: int = 8
    block_step: int = 4
    block_match_atol: float = 1.5
    block_shift_thresh: float = 20.0
    sift_ratio: float = 0.75
    sift_min_dist: float = 15.0
    sift_dilate: int = 15

    def __post_init__(self) -> None:
        if not 1 <= self.ela_quality <= 100:
            raise ValueError(f"ela_quality must be in [1, 100], got {self.ela_quality}")
        if self.noise_block_size < 1:
            raise ValueError(f"noise_block_size must be >= 1, got {self.noise_block_size}")
        # cv2.dct is only used on even-sized blocks here, and we keep DCT_KEEP x DCT_KEEP coefficients.
        if self.block_size < DCT_KEEP or self.block_size % 2 != 0:
            raise ValueError(
                f"block_size must be an even integer >= {DCT_KEEP}, got {self.block_size}"
            )
        if self.block_step < 1:
            raise ValueError(f"block_step must be >= 1, got {self.block_step}")
        if not 0.0 < self.sift_ratio <= 1.0:
            raise ValueError(f"sift_ratio must be in (0, 1], got {self.sift_ratio}")
        if self.sift_dilate < 1 or self.sift_dilate % 2 == 0:
            raise ValueError(f"sift_dilate must be a positive odd integer, got {self.sift_dilate}")


def _block_variance_map(arr: np.ndarray, block: int) -> np.ndarray:
    """Variance of each non-overlapping ``block`` x ``block`` tile, broadcast back to pixels.

    Pixels in the partial border strip (not covered by a full tile) stay 0,
    matching the original loop-based implementation.
    """
    h, w = arr.shape
    out = np.zeros((h, w), dtype=np.float32)
    n_rows, n_cols = h // block, w // block
    if n_rows == 0 or n_cols == 0:
        return out
    covered = arr[: n_rows * block, : n_cols * block]
    tiles = covered.reshape(n_rows, block, n_cols, block)
    tile_var = tiles.var(axis=(1, 3), dtype=np.float64).astype(np.float32)
    expanded = np.repeat(np.repeat(tile_var, block, axis=0), block, axis=1)
    out[: n_rows * block, : n_cols * block] = expanded
    return out


class Forensics:
    """Computes suspicion maps for a single BGR image."""

    def __init__(self, img_bgr: np.ndarray, config: Optional[DetectorConfig] = None) -> None:
        if not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
            raise ValueError("img_bgr must be an HxWx3 BGR numpy array")
        if img_bgr.dtype != np.uint8:
            raise ValueError(f"img_bgr must be uint8, got {img_bgr.dtype}")
        self.img_bgr = img_bgr
        self.config = config or DetectorConfig()
        self.gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    @classmethod
    def from_path(cls, path: str | os.PathLike, config: Optional[DetectorConfig] = None) -> "Forensics":
        """Build from an image file; raises a clear error if it cannot be read."""
        path_str = os.fspath(path)
        if not os.path.isfile(path_str):
            raise FileNotFoundError(f"Image file does not exist: {path_str}")
        img = cv2.imread(path_str, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"OpenCV could not decode the image: {path_str}")
        return cls(img, config)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.gray.shape

    def compute(self, method: str) -> np.ndarray:
        """Dispatch to one detector by name from ``METHODS``."""
        dispatch: Dict[str, Callable[[], np.ndarray]] = {
            'ela': self.run_ela,
            'noise': self.run_noise_variance,
            'gradient': self.run_gradient_analysis,
            'copy_move_block': self.run_copy_move_block,
            'copy_move_sift': self.run_copy_move_sift,
        }
        if method not in dispatch:
            raise KeyError(f"Unknown method '{method}'. Valid: {METHODS}")
        return dispatch[method]()

    def run_ela(self) -> np.ndarray:
        """Error Level Analysis (Krawetz, 2007), JPEG re-encode done in memory."""
        rgb = Image.fromarray(np.ascontiguousarray(self.img_bgr[:, :, ::-1]))
        buffer = io.BytesIO()
        rgb.save(buffer, format='JPEG', quality=self.config.ela_quality)
        buffer.seek(0)
        resaved = Image.open(buffer).convert('RGB')

        diff = ImageChops.difference(rgb, resaved)
        max_diff = max(band[1] for band in diff.getextrema())
        scale = ELA_MAX_VALUE / max_diff if max_diff > 0 else 1.0
        enhanced = ImageEnhance.Brightness(diff).enhance(scale)

        gray = cv2.cvtColor(np.asarray(enhanced), cv2.COLOR_RGB2GRAY)
        return gray.astype(np.float32) / GRAY_MAX

    def run_noise_variance(self) -> np.ndarray:
        """Noise inconsistency via block variance of the high-pass residual (Mahdian & Saic, 2009)."""
        gray_f = self.gray.astype(np.float32)
        blurred = cv2.GaussianBlur(gray_f, (NOISE_GAUSSIAN_KSIZE, NOISE_GAUSSIAN_KSIZE), 0)
        residual = gray_f - blurred
        variance = _block_variance_map(residual, self.config.noise_block_size)
        return cv2.normalize(variance, None, 0.0, 1.0, cv2.NORM_MINMAX).astype(np.float32)

    def run_gradient_analysis(self) -> np.ndarray:
        """Gradient magnitude (Sobel) normalised to [0, 1] (Mahdian & Saic, 2007)."""
        sobel_x = cv2.Sobel(self.gray, cv2.CV_64F, 1, 0, ksize=SOBEL_KSIZE)
        sobel_y = cv2.Sobel(self.gray, cv2.CV_64F, 0, 1, ksize=SOBEL_KSIZE)
        magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        return cv2.normalize(magnitude, None, 0.0, 1.0, cv2.NORM_MINMAX).astype(np.float32)

    def run_copy_move_block(self) -> np.ndarray:
        """Block-based copy-move detection on DCT features (Fridrich et al., 2003)."""
        cfg = self.config
        block, step = cfg.block_size, cfg.block_step
        h, w = self.gray.shape
        match_map = np.zeros((h, w), dtype=np.float32)
        if block > min(h, w):
            return match_map

        features, coords = [], []
        for y in range(0, h - block + 1, step):
            for x in range(0, w - block + 1, step):
                patch = self.gray[y:y + block, x:x + block].astype(np.float32)
                features.append(cv2.dct(patch)[:DCT_KEEP, :DCT_KEEP].ravel())
                coords.append((x, y))
        if not features:
            return match_map

        feats = np.asarray(features, dtype=np.float64)
        order = np.lexsort(feats.T)
        sorted_feats = feats[order]
        # Vectorised np.allclose(feats[i], feats[i+1], atol=...) for adjacent pairs in sorted order.
        diffs = np.abs(sorted_feats[1:] - sorted_feats[:-1])
        close = np.all(diffs <= cfg.block_match_atol + 1e-5 * np.abs(sorted_feats[1:]), axis=1)

        for i in np.flatnonzero(close):
            pos1, pos2 = coords[order[i]], coords[order[i + 1]]
            if np.hypot(pos1[0] - pos2[0], pos1[1] - pos2[1]) > cfg.block_shift_thresh:
                for x, y in (pos1, pos2):
                    cv2.rectangle(match_map, (x, y), (x + block, y + block), 1.0, -1)
        return np.clip(match_map, 0.0, 1.0)

    def run_copy_move_sift(self) -> np.ndarray:
        """Keypoint-based copy-move detection with SIFT self-matching (Amerini et al., 2011)."""
        cfg = self.config
        h, w = self.gray.shape
        match_map = np.zeros((h, w), dtype=np.float32)

        sift = cv2.SIFT_create()
        keypoints, descriptors = sift.detectAndCompute(self.gray, None)
        if descriptors is None or len(keypoints) < 2:
            return match_map

        # Matching the image against itself: each keypoint's nearest neighbour is itself
        # (distance 0), so ask for one extra neighbour, drop the self-match, and apply
        # the ratio test to the two nearest *other* keypoints.
        matcher = cv2.BFMatcher()
        matches = matcher.knnMatch(descriptors, descriptors, k=KNN_NEIGHBOURS + 1)
        for neighbours in matches:
            others = [d for d in neighbours if d.trainIdx != d.queryIdx]
            if len(others) < KNN_NEIGHBOURS:
                continue
            m, n = others[0], others[1]
            if m.distance < cfg.sift_ratio * n.distance:
                pt1 = tuple(map(int, keypoints[m.queryIdx].pt))
                pt2 = tuple(map(int, keypoints[m.trainIdx].pt))
                if np.hypot(pt1[0] - pt2[0], pt1[1] - pt2[1]) > cfg.sift_min_dist:
                    cv2.line(match_map, pt1, pt2, 1.0, thickness=SIFT_LINE_THICKNESS)

        kernel = np.ones((cfg.sift_dilate, cfg.sift_dilate), np.uint8)
        match_map = cv2.dilate(match_map, kernel)
        return np.clip(match_map, 0.0, 1.0)


def compute_maps(img_bgr: np.ndarray, config: Optional[DetectorConfig] = None, methods: Sequence[str] = METHODS,) -> Dict[str, np.ndarray]:
    """Compute the requested detector maps for one image, keyed by method name."""
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise KeyError(f"Unknown methods {unknown}. Valid: {METHODS}")
    detector = Forensics(img_bgr, config)
    return {m: detector.compute(m) for m in methods}
