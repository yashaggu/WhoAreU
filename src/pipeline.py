"""Dataset access, cached detector maps, batch evaluation and single-image analysis."""
from __future__ import annotations

import hashlib
import logging
import os
import random
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from glob import glob
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

import evaluation
from detectors import METHODS, METHOD_CONFIG_FIELDS, METHOD_VERSIONS, DetectorConfig, compute_maps
from model import ForensicModel

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, 'data', 'CASIA2')
DEFAULT_CACHE_DIR = os.path.join(REPO_ROOT, 'cache', 'maps')
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
GT_SUFFIX = '_gt'
MASK_BINARY_CUTOFF = 127
DEFAULT_SEED = 0

Sample = Tuple[str, str]   # (image_path, mask_path) for tampered samples
Verdict = Dict[str, Any]


# ----------------------------------------------------------------------------
# Dataset access
# ----------------------------------------------------------------------------

def _is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS


def _list_images(folder: str) -> List[str]:
    files = glob(os.path.join(folder, '**', '*.*'), recursive=True)
    return sorted(p for p in files if os.path.isfile(p) and _is_image(p))


class DatasetLoader:
    """Loads CASIA v2.0 tampered (Tp), authentic (Au) and ground-truth (Gt) files."""

    def __init__(self, base_dir: Optional[str] = None) -> None:
        self.base_dir = os.path.abspath(base_dir or DEFAULT_DATA_DIR)
        self.tp_dir = os.path.join(self.base_dir, 'Tp')
        self.gt_dir = os.path.join(self.base_dir, 'Gt')
        self.au_dir = os.path.join(self.base_dir, 'Au')

    def _gt_index(self) -> Dict[str, str]:
        """Map mask basename with the ``_gt`` suffix stripped to its path."""
        index: Dict[str, str] = {}
        for gt_path in _list_images(self.gt_dir):
            stem = os.path.splitext(os.path.basename(gt_path))[0]
            if stem.endswith(GT_SUFFIX):
                stem = stem[: -len(GT_SUFFIX)]
            index[stem] = gt_path
        return index

    def list_tampered(self) -> List[Sample]:
        """All (image, mask) pairs in Tp that have a ground-truth mask, sorted by image path."""
        gt_index = self._gt_index()
        pairs: List[Sample] = []
        for img_path in _list_images(self.tp_dir):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            if stem in gt_index:
                pairs.append((img_path, gt_index[stem]))
        logger.info("Matched %d tampered images with ground-truth masks (of %d in Tp).",
                    len(pairs), len(_list_images(self.tp_dir)))
        return pairs

    def list_authentic(self) -> List[str]:
        return _list_images(self.au_dir)

    @staticmethod
    def _sample_n(items: Sequence[Any], limit: Optional[int], seed: int) -> List[Any]:
        if limit is None:
            return list(items)
        if limit > len(items):
            raise ValueError(f"Requested {limit} samples but only {len(items)} are available")
        return random.Random(seed).sample(list(items), limit)

    def get_tampered_samples(self, limit: Optional[int] = None, seed: int = DEFAULT_SEED) -> List[Sample]:
        """Deterministic random subset of tampered (image, mask) pairs.

        The returned order is the sampling order, so slicing it yields disjoint
        train/test subsets for the same seed.
        """
        return self._sample_n(self.list_tampered(), limit, seed)

    def get_authentic_samples(self, limit: Optional[int] = None, seed: int = DEFAULT_SEED) -> List[str]:
        """Deterministic random subset of authentic image paths."""
        return self._sample_n(self.list_authentic(), limit, seed)

    @staticmethod
    def load_mask(mask_path: str, image_shape: Tuple[int, int]) -> np.ndarray:
        """Load a ground-truth mask as uint8 {0, 1}, resized to ``image_shape`` (H, W)."""
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not read mask: {mask_path}")
        h, w = image_shape
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return (mask > MASK_BINARY_CUTOFF).astype(np.uint8)

    def load_sample_pair(self, img_path: str, mask_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return (BGR image, binary uint8 {0, 1} mask resized to the image)."""
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {img_path}")
        return image, self.load_mask(mask_path, image.shape[:2])


# ----------------------------------------------------------------------------
# Map cache and worker
# ----------------------------------------------------------------------------

class MapCache:
    """Detector-map cache.

    Without ``cache_dir`` maps are kept in an in-memory dict. With ``cache_dir``
    each map is written to ``<cache_dir>/<key>.npz`` and read back from disk on
    demand; nothing is kept in RAM, which bounds memory use on large runs.
    """

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        self.cache_dir = os.path.abspath(cache_dir) if cache_dir else None
        self._memory: Dict[str, np.ndarray] = {}
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    def _disk_path(self, key: str) -> str:
        assert self.cache_dir is not None
        return os.path.join(self.cache_dir, f"{key}.npz")

    def get(self, key: str) -> Optional[np.ndarray]:
        if self.cache_dir is None:
            return self._memory.get(key)
        path = self._disk_path(key)
        if not os.path.isfile(path):
            return None
        try:
            with np.load(path) as data:
                return data['map']
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, EOFError):
            # A truncated or corrupt entry (e.g. from an interrupted run) is a cache miss.
            logger.warning("Discarding unreadable cache entry %s", path)
            os.remove(path)
            return None

    def put(self, key: str, arr: np.ndarray) -> None:
        if self.cache_dir is None:
            self._memory[key] = arr
            return
        # Write to a temporary file then rename, so an interrupted write never leaves a partial entry.
        final = self._disk_path(key)
        tmp = f"{final[:-len('.npz')]}.{os.getpid()}.tmp.npz"
        np.savez(tmp, map=arr)
        os.replace(tmp, final)

    def clear_memory(self) -> None:
        self._memory.clear()


@dataclass(frozen=True)
class MapTask:
    """Picklable unit of work: compute some detector maps for one image + distortion."""

    img_path: str
    distortion: str
    methods: Tuple[str, ...]
    config: DetectorConfig


def run_map_task(task: MapTask) -> Dict[str, np.ndarray]:
    """Module-level worker (required for ProcessPoolExecutor under macOS spawn)."""
    img = cv2.imread(task.img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {task.img_path}")
    img = evaluation.apply_distortion(img, task.distortion)
    return compute_maps(img, task.config, task.methods)


def map_cache_key(img_path: str, distortion: str, method: str, config: DetectorConfig) -> str:
    """Stable key covering the image file, distortion, method and the config fields it uses."""
    stat = os.stat(img_path)
    relevant = tuple((f, getattr(config, f)) for f in METHOD_CONFIG_FIELDS[method])
    parts: Tuple[Any, ...] = (os.path.abspath(img_path), stat.st_size, stat.st_mtime_ns,
                              distortion, method, relevant)
    # Version 1 is left out of the key so maps cached before versioning existed stay valid.
    if METHOD_VERSIONS[method] > 1:
        parts += (('version', METHOD_VERSIONS[method]),)
    raw = repr(parts)
    return hashlib.sha1(raw.encode('utf-8')).hexdigest()


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------

class ForensicPipeline:
    """Compute detector maps, fuse them, threshold them and evaluate against ground truth."""

    def __init__(
        self,
        weights: Optional[Mapping[str, float]] = None,
        config: Optional[DetectorConfig] = None,
        binarize_method: str = 'otsu',
        threshold: float = evaluation.DEFAULT_THRESHOLD,
        apply_post: bool = False,
        cache: Optional[MapCache] = None,
        n_jobs: int = 1,
    ) -> None:
        self.weights = dict(weights) if weights is not None else None
        self.config = config or DetectorConfig()
        self.binarize_method = binarize_method
        self.threshold = threshold
        self.apply_post = apply_post
        self.cache = cache or MapCache()
        self.n_jobs = max(1, int(n_jobs))

    # -- maps ----------------------------------------------------------------
    def maps_for_images(
        self,
        img_paths: Sequence[str],
        distortion: str = 'clean',
        config: Optional[DetectorConfig] = None,
        methods: Sequence[str] = METHODS,
    ) -> List[Dict[str, np.ndarray]]:
        """Detector maps for each image, using the cache and parallel workers for misses."""
        cfg = config or self.config
        results: List[Dict[str, np.ndarray]] = [{} for _ in img_paths]
        pending: List[Tuple[int, MapTask, List[str]]] = []
        for i, path in enumerate(img_paths):
            missing: List[str] = []
            for method in methods:
                arr = self.cache.get(map_cache_key(path, distortion, method, cfg))
                if arr is None:
                    missing.append(method)
                else:
                    results[i][method] = arr
            if missing:
                pending.append((i, MapTask(path, distortion, tuple(missing), cfg), missing))

        tasks = [task for _, task, _ in pending]
        computed = self._run_tasks(tasks)
        for (i, task, _), maps in zip(pending, computed):
            for method in task.methods:
                key = map_cache_key(task.img_path, distortion, method, cfg)
                self.cache.put(key, maps[method])
                results[i][method] = maps[method]
        return results

    def _run_tasks(self, tasks: Sequence[MapTask]) -> List[Dict[str, np.ndarray]]:
        if not tasks:
            return []
        if self.n_jobs == 1 or len(tasks) == 1:
            return [run_map_task(t) for t in tasks]
        with ProcessPoolExecutor(max_workers=self.n_jobs) as pool:
            return list(pool.map(run_map_task, tasks, chunksize=1))

    def get_maps(self, img_path: str, distortion: str = 'clean',
                 config: Optional[DetectorConfig] = None) -> Dict[str, np.ndarray]:
        return self.maps_for_images([img_path], distortion, config)[0]

    # -- fusion and thresholding ---------------------------------------------
    def fuse(self, maps: Mapping[str, np.ndarray], weights: Optional[Mapping[str, float]] = None) -> np.ndarray:
        return evaluation.fuse_maps(maps, weights if weights is not None else self.weights)

    def binarize(self, fused: np.ndarray, binarize_method: Optional[str] = None,
                 threshold: Optional[float] = None, apply_post: Optional[bool] = None) -> np.ndarray:
        method = binarize_method or self.binarize_method
        thr = self.threshold if threshold is None else threshold
        mask = evaluation.binarize(fused, method=method, threshold=thr)
        if self.apply_post if apply_post is None else apply_post:
            mask = evaluation.post_process_mask(mask)
        return mask

    # -- batch evaluation ----------------------------------------------------
    def evaluate(
        self,
        samples: Sequence[Sample],
        distortion: str = 'clean',
        weights: Optional[Mapping[str, float]] = None,
        binarize_method: Optional[str] = None,
        threshold: Optional[float] = None,
        apply_post: Optional[bool] = None,
        config: Optional[DetectorConfig] = None,
        with_auc: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate (image, mask) samples. Returns {'summary': {...}, 'per_image': [...]}.

        Each per-image entry holds the metric dict plus the pixel ROC-AUC of the
        fused map (threshold-free). Summary values are means across images.
        """
        if not samples:
            raise ValueError("No samples to evaluate")
        img_paths = [s[0] for s in samples]
        all_maps = self.maps_for_images(img_paths, distortion, config)

        per_image: List[Dict[str, Any]] = []
        for (img_path, mask_path), maps in zip(samples, all_maps):
            fused = self.fuse(maps, weights)
            gt = DatasetLoader.load_mask(mask_path, fused.shape)
            pred = self.binarize(fused, binarize_method, threshold, apply_post)
            row: Dict[str, Any] = {'image': os.path.basename(img_path), 'distortion': distortion}
            row.update(evaluation.compute_metrics(pred, gt))
            if with_auc:
                row['ROC-AUC'] = evaluation.pixel_roc_auc(fused, gt)
            per_image.append(row)

        summary: Dict[str, Any] = {'n': len(per_image), 'distortion': distortion}
        for name in evaluation.METRIC_NAMES:
            summary[name] = float(np.mean([r[name] for r in per_image]))
        if with_auc:
            summary['ROC-AUC'] = float(np.nanmean([r['ROC-AUC'] for r in per_image]))
        return {'summary': summary, 'per_image': per_image}


# ----------------------------------------------------------------------------
# Single-image analysis (experiment 4)
# ----------------------------------------------------------------------------

def fused_maps_and_gt(
    pipe: ForensicPipeline,
    samples: Sequence[Sample],
    distortion: str = 'clean',
    weights: Optional[Mapping[str, float]] = None,
    config: Optional[DetectorConfig] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Fused full-resolution map and resized binary GT for each (image, mask) sample.

    Lets callers sweep thresholds without recomputing detector maps.
    """
    all_maps = pipe.maps_for_images([s[0] for s in samples], distortion, config)
    out = []
    for (_, mask_path), maps in zip(samples, all_maps):
        fused = pipe.fuse(maps, weights)
        out.append((fused, DatasetLoader.load_mask(mask_path, fused.shape)))
    return out


def analyze_image(path: str, model: ForensicModel, cache: Optional[MapCache] = None) -> Verdict:
    """Run the learned model on one image and return maps, fused map, mask and verdict."""
    pipe = ForensicPipeline(
        weights=model.weights,
        config=model.detector_config(),
        binarize_method='fixed',
        threshold=model.pixel_threshold,
        cache=cache,
    )
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    maps = pipe.get_maps(path)
    fused = pipe.fuse(maps)
    mask = pipe.binarize(fused)
    # The image threshold was calibrated on maps downsampled with INTER_AREA, so score the
    # same representation here to keep training and inference consistent.
    size = model.metadata.get('downsample_size')
    scored = (cv2.resize(fused, (size, size), interpolation=cv2.INTER_AREA) if size else fused)
    score = evaluation.image_forgery_score(scored, model.pixel_threshold)
    forged = score >= model.image_threshold
    verdict = 'FORGED' if forged else 'AUTHENTIC'
    summary = (f"{verdict}: {model.image_score_name} = {score:.4f} "
               f"{'>=' if forged else '<'} image threshold {model.image_threshold:.4f} "
               f"(pixel threshold {model.pixel_threshold:.4f})")
    return {
        'path': path,
        'image_bgr': image,
        'maps': maps,
        'fused': fused,
        'mask': mask,
        'score': score,
        'image_threshold': model.image_threshold,
        'pixel_threshold': model.pixel_threshold,
        'verdict': verdict,
        'summary': summary,
    }


def plot_analysis(result: Verdict, figsize: Tuple[float, float] = (15, 9)) -> Any:
    """Plot original, per-method maps, fused heatmap and binary mask. Returns the figure."""
    import matplotlib.pyplot as plt

    maps = result['maps']
    panels: List[Tuple[str, np.ndarray, Optional[str], Optional[Tuple[float, float]]]] = [
        ('Fused heatmap', result['fused'], 'magma', (0.0, 1.0)),
        ('Binary mask', result['mask'], 'gray', (0, 1)),
    ]
    for method in METHODS:
        panels.append((method, maps[method], 'viridis', (0.0, 1.0)))

    fig, axes = plt.subplots(2, 4, figsize=figsize)
    axes = axes.ravel()
    axes[0].imshow(cv2.cvtColor(result['image_bgr'], cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original image')
    for ax, (title, data, cmap, clim) in zip(axes[1:], panels):
        im = ax.imshow(data, cmap=cmap, vmin=clim[0] if clim else None, vmax=clim[1] if clim else None)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(result['summary'], fontsize=11)
    fig.tight_layout()
    return fig
