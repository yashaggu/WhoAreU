"""Gradient-based fitting of fusion weights and the pixel threshold, plus block-size search.

Model (per pixel, per image n):
    w      = f + (1 - K f) * softmax(theta)    fusion weights on the simplex, each >= f (WEIGHT_FLOOR)
    tau    = lo + (hi - lo) * sigmoid(t)       learned pixel threshold in [TAU_MIN, TAU_MAX]
    F      = sum_k w_k * M_k                   fused suspicion map
    P      = sigmoid(SHARPNESS * (F - tau))    soft binary prediction
    loss   = 1 - mean_n SoftDice(P_n, G_n) + lambda * sum_k (w_k - 1/K)^2

Why the constraints: unconstrained, the fit collapsed onto one detector (noise ~0.86)
and drove tau to ~0.02, flagging ~84% of pixels -- barely better than flagging every
pixel. Bounding tau rules out that "flag everything" solution, the floor keeps every
detector in the fusion, and the uniform penalty (UNIFORM_PENALTY) discourages a
single detector from taking almost all the weight.

Gradients are analytic (numpy). Optimisation is full-batch Adam, one step per
epoch. Maps and masks are downsampled to a fixed size for speed.
"""
from __future__ import annotations

import dataclasses
import datetime
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

import evaluation
from detectors import METHODS, DetectorConfig
from model import IMAGE_SCORE_NAME, ForensicModel
from pipeline import DatasetLoader, ForensicPipeline

logger = logging.getLogger(__name__)

DOWNSAMPLE_SIZE = 128
SHARPNESS = 20.0
LEARNING_RATE = 0.05
EPOCHS = 200
INIT_STD = 0.01
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8
DICE_SMOOTH = 1.0
TAU_MIN = 0.1
TAU_MAX = 0.9
WEIGHT_FLOOR = 0.05
UNIFORM_PENALTY = 0.1
MASK_BINARY_CUTOFF = 0.5
GRAD_CHECK_STEP = 1e-6
GRAD_CHECK_TOL = 1e-5
DEFAULT_BLOCK_CANDIDATES = (4, 8, 16, 32)
DEFAULT_NOISE_CANDIDATES = (64,)
VAL_FRACTION = 0.25
DEFAULT_SEED = 0

Sample = Tuple[str, str]


# ----------------------------------------------------------------------------
# Data preparation
# ----------------------------------------------------------------------------

@dataclass
class MapDataset:
    """Downsampled detector maps for N images. ``gts`` is None for authentic-only sets."""

    maps: np.ndarray                  # (N, K, S, S) float64 in [0, 1]
    gts: Optional[np.ndarray]         # (N, S, S) float64 in {0, 1}
    methods: Tuple[str, ...]

    def __len__(self) -> int:
        return int(self.maps.shape[0])


def _resize(arr: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(arr.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)


def build_dataset(
    pipe: ForensicPipeline,
    items: Sequence[Any],
    config: DetectorConfig,
    methods: Sequence[str] = METHODS,
    size: int = DOWNSAMPLE_SIZE,
    with_gt: bool = True,
) -> MapDataset:
    """Compute (cached) maps for ``items`` and downsample them to ``size`` x ``size``.

    With ``with_gt`` the items are (image, mask) pairs; otherwise image paths.
    """
    img_paths = [it[0] for it in items] if with_gt else list(items)
    all_maps = pipe.maps_for_images(img_paths, config=config, methods=methods)

    maps_out = np.zeros((len(img_paths), len(methods), size, size), dtype=np.float64)
    gts_out = np.zeros((len(img_paths), size, size), dtype=np.float64) if with_gt else None
    for n, maps in enumerate(all_maps):
        for k, method in enumerate(methods):
            maps_out[n, k] = _resize(maps[method], size)
        if with_gt:
            h, w = maps[methods[0]].shape
            mask = DatasetLoader.load_mask(items[n][1], (h, w)).astype(np.float32)
            small = _resize(mask, size)
            gts_out[n] = (small >= MASK_BINARY_CUTOFF).astype(np.float64)
    return MapDataset(maps=maps_out, gts=gts_out, methods=tuple(methods))


def split_fit_val(samples: Sequence[Any], val_fraction: float = VAL_FRACTION) -> Tuple[List[Any], List[Any]]:
    """Split an ordered sample list into (fit, val) using the tail as validation."""
    n_val = max(1, int(round(len(samples) * val_fraction)))
    if n_val >= len(samples):
        raise ValueError("Not enough samples to hold out a validation split")
    return list(samples[:-n_val]), list(samples[-n_val:])


# ----------------------------------------------------------------------------
# Soft-Dice model: loss and analytic gradient
# ----------------------------------------------------------------------------

def unpack(x: np.ndarray, k: int) -> Tuple[np.ndarray, float]:
    """Split parameter vector x = [theta (K), t] into softmax logits and the threshold logit."""
    return x[:k], float(x[k])


def softmax(theta: np.ndarray) -> np.ndarray:
    z = theta - np.max(theta)
    e = np.exp(z)
    return e / e.sum()


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def weights_from_theta(theta: np.ndarray, floor: float = WEIGHT_FLOOR) -> np.ndarray:
    """Floored softmax: every weight >= ``floor`` and the weights sum to 1."""
    k = theta.size
    if not 0.0 <= floor * k < 1.0:
        raise ValueError(f"weight floor {floor} is infeasible for {k} detectors")
    return floor + (1.0 - k * floor) * softmax(theta)


def tau_from_t(t: float) -> float:
    """Map an unconstrained logit to a threshold in [TAU_MIN, TAU_MAX]."""
    return float(TAU_MIN + (TAU_MAX - TAU_MIN) * sigmoid(t))


def loss_and_grad(
    x: np.ndarray,
    maps: np.ndarray,
    gts: np.ndarray,
    sharpness: float = SHARPNESS,
    penalty: float = UNIFORM_PENALTY,
) -> Tuple[float, np.ndarray]:
    """Mean soft-Dice loss plus the uniform-weight penalty, and its gradient wrt x = [theta, t]."""
    k = maps.shape[1]
    theta, t = unpack(x, k)
    soft = softmax(theta)
    w = weights_from_theta(theta)
    s_t = float(sigmoid(t))
    tau = TAU_MIN + (TAU_MAX - TAU_MIN) * s_t

    fused = np.einsum('k,nkij->nij', w, maps)
    prob = sigmoid(sharpness * (fused - tau))

    n = maps.shape[0]
    inter = (prob * gts).sum(axis=(1, 2))
    union = prob.sum(axis=(1, 2)) + gts.sum(axis=(1, 2))
    denom = union + DICE_SMOOTH
    dice = (2.0 * inter + DICE_SMOOTH) / denom
    deviation = w - 1.0 / k
    loss = float(1.0 - dice.mean() + penalty * np.sum(deviation ** 2))

    # d loss / d P[n, i, j]
    d_dice_d_inter = 2.0 / denom
    d_dice_d_union = -(2.0 * inter + DICE_SMOOTH) / denom ** 2
    d_loss_d_prob = -(1.0 / n) * (
        d_dice_d_inter[:, None, None] * gts + d_dice_d_union[:, None, None]
    )
    # P = sigmoid(s * (F - tau)): dP/dF = s P (1 - P), dP/dtau = -s P (1 - P)
    d_loss_d_fused = d_loss_d_prob * sharpness * prob * (1.0 - prob)

    grad_w = np.einsum('nij,nkij->k', d_loss_d_fused, maps) + 2.0 * penalty * deviation
    grad_tau = -float(d_loss_d_fused.sum())
    # w = f + (1 - K f) softmax(theta); softmax Jacobian: ds_k/dtheta_j = s_k (delta_kj - s_j)
    grad_theta = (1.0 - k * WEIGHT_FLOOR) * soft * (grad_w - np.dot(soft, grad_w))
    # tau = lo + (hi - lo) sigmoid(t)
    grad_t = grad_tau * (TAU_MAX - TAU_MIN) * s_t * (1.0 - s_t)

    return loss, np.concatenate([grad_theta, [grad_t]])


def loss_only(x: np.ndarray, maps: np.ndarray, gts: np.ndarray, sharpness: float = SHARPNESS,
              penalty: float = UNIFORM_PENALTY) -> float:
    return loss_and_grad(x, maps, gts, sharpness, penalty)[0]


def numerical_gradient(
    fn: Any,
    x: np.ndarray,
    step: float = GRAD_CHECK_STEP,
) -> np.ndarray:
    """Central finite differences of scalar function fn at x."""
    grad = np.zeros_like(x, dtype=np.float64)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += step
        xm[i] -= step
        grad[i] = (fn(xp) - fn(xm)) / (2.0 * step)
    return grad


def gradient_check(
    maps: np.ndarray,
    gts: np.ndarray,
    x: Optional[np.ndarray] = None,
    sharpness: float = SHARPNESS,
    step: float = GRAD_CHECK_STEP,
) -> float:
    """Maximum relative error between analytic and finite-difference gradients.

    Inputs are cast to float64. A value below ``GRAD_CHECK_TOL`` means the
    analytic gradient agrees with the loss.
    """
    maps = np.asarray(maps, dtype=np.float64)
    gts = np.asarray(gts, dtype=np.float64)
    k = maps.shape[1]
    if x is None:
        rng = np.random.default_rng(DEFAULT_SEED)
        x = np.concatenate([rng.normal(0.0, 1.0, k), [0.3]])
    x = np.asarray(x, dtype=np.float64)
    _, analytic = loss_and_grad(x, maps, gts, sharpness)
    numeric = numerical_gradient(lambda p: loss_only(p, maps, gts, sharpness), x, step)
    denom = np.maximum(np.abs(analytic) + np.abs(numeric), 1e-12)
    return float(np.max(np.abs(analytic - numeric) / denom))


# ----------------------------------------------------------------------------
# Adam and training loop
# ----------------------------------------------------------------------------

def adam_step(
    x: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step: int,
    lr: float = LEARNING_RATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = ADAM_BETA1 * m + (1.0 - ADAM_BETA1) * grad
    v = ADAM_BETA2 * v + (1.0 - ADAM_BETA2) * grad ** 2
    m_hat = m / (1.0 - ADAM_BETA1 ** step)
    v_hat = v / (1.0 - ADAM_BETA2 ** step)
    x = x - lr * m_hat / (np.sqrt(v_hat) + ADAM_EPS)
    return x, m, v


def hard_metrics(ds: MapDataset, weights: np.ndarray, tau: float) -> Dict[str, float]:
    """Mean per-image hard pixel F1 using the learned threshold and using Otsu."""
    fused = np.einsum('k,nkij->nij', weights, ds.maps)
    f1_learned, f1_otsu = [], []
    for n in range(fused.shape[0]):
        f = fused[n].astype(np.float32)
        gt = (ds.gts[n] > MASK_BINARY_CUTOFF).astype(np.uint8)
        pred_learned = (f >= tau).astype(np.uint8)
        pred_otsu = evaluation.binarize(f, method='otsu')
        f1_learned.append(evaluation.compute_metrics(pred_learned, gt)['F1-Score'])
        f1_otsu.append(evaluation.compute_metrics(pred_otsu, gt)['F1-Score'])
    return {'f1_learned': float(np.mean(f1_learned)), 'f1_otsu': float(np.mean(f1_otsu))}


@dataclass
class FitResult:
    weights: Dict[str, float]
    tau: float
    theta: np.ndarray
    t: float
    history: List[Dict[str, float]] = field(default_factory=list)

    def weight_vector(self, methods: Sequence[str] = METHODS) -> np.ndarray:
        return np.array([self.weights[m] for m in methods], dtype=np.float64)


def _snapshot(epoch: int, x: np.ndarray, train: MapDataset, val: Optional[MapDataset],
              sharpness: float) -> Dict[str, float]:
    k = train.maps.shape[1]
    theta, t = unpack(x, k)
    w = weights_from_theta(theta)
    tau = tau_from_t(t)
    row: Dict[str, float] = {'epoch': float(epoch), 'tau': tau,
                             'train_loss': loss_only(x, train.maps, train.gts, sharpness)}
    for name, value in hard_metrics(train, w, tau).items():
        row[f'train_{name}'] = value
    for m, wi in zip(train.methods, w):
        row[f'w_{m}'] = float(wi)
    if val is not None:
        row['val_loss'] = loss_only(x, val.maps, val.gts, sharpness)
        for name, value in hard_metrics(val, w, tau).items():
            row[f'val_{name}'] = value
    return row


def fit_weights(
    train: MapDataset,
    val: Optional[MapDataset] = None,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    sharpness: float = SHARPNESS,
    seed: int = DEFAULT_SEED,
) -> FitResult:
    """Learn softmax fusion weights and the threshold tau by full-batch Adam."""
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    k = len(train.methods)
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(0.0, INIT_STD, k), [0.0]])
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        _, grad = loss_and_grad(x, train.maps, train.gts, sharpness)
        history.append(_snapshot(epoch - 1, x, train, val, sharpness))
        x, m, v = adam_step(x, grad, m, v, epoch, lr)
    history.append(_snapshot(epochs, x, train, val, sharpness))

    theta, t = unpack(x, k)
    w = weights_from_theta(theta)
    return FitResult(
        weights={name: float(wi) for name, wi in zip(train.methods, w)},
        tau=tau_from_t(t),
        theta=theta.copy(),
        t=t,
        history=history,
    )


# ----------------------------------------------------------------------------
# Block-size search
# ----------------------------------------------------------------------------

def search_block_size(
    pipe: ForensicPipeline,
    fit_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    block_candidates: Sequence[int] = DEFAULT_BLOCK_CANDIDATES,
    noise_candidates: Sequence[int] = DEFAULT_NOISE_CANDIDATES,
    base_config: Optional[DetectorConfig] = None,
    **fit_kwargs: Any,
) -> Tuple[DetectorConfig, List[Dict[str, float]]]:
    """Grid search over block sizes: refit weights per candidate, score hard F1 on validation.

    Only the candidate-dependent maps are recomputed (the pipeline's map cache
    reuses the rest). Returns the best config and one result row per candidate.
    """
    base = base_config or DetectorConfig()
    rows: List[Dict[str, float]] = []
    best: Optional[Tuple[Tuple[float, int, int], DetectorConfig]] = None

    for block in block_candidates:
        for noise_block in noise_candidates:
            cfg = dataclasses.replace(base, block_size=int(block), noise_block_size=int(noise_block))
            fit_ds = build_dataset(pipe, fit_samples, cfg)
            val_ds = build_dataset(pipe, val_samples, cfg)
            fit = fit_weights(fit_ds, val_ds, **fit_kwargs)
            w = fit.weight_vector()
            val_metrics = hard_metrics(val_ds, w, fit.tau)
            val_loss = loss_only(np.concatenate([fit.theta, [fit.t]]), val_ds.maps, val_ds.gts)
            row = {
                'block_size': int(block),
                'noise_block_size': int(noise_block),
                'val_f1_learned': val_metrics['f1_learned'],
                'val_f1_otsu': val_metrics['f1_otsu'],
                'val_loss': float(val_loss),
                'fit_tau': fit.tau,
            }
            rows.append(row)
            logger.info("block=%d noise=%d val F1 (learned tau)=%.4f",
                        block, noise_block, row['val_f1_learned'])
            key = (row['val_f1_learned'], -int(block), -int(noise_block))
            if best is None or key > best[0]:
                best = (key, cfg)

    assert best is not None
    return best[1], rows


# ----------------------------------------------------------------------------
# Image-level decision
# ----------------------------------------------------------------------------

def image_scores(ds: MapDataset, weights: np.ndarray, tau: float) -> np.ndarray:
    """Per-image score: fraction of fused pixels >= tau (downsampled maps)."""
    fused = np.einsum('k,nkij->nij', weights, ds.maps)
    return (fused >= tau).mean(axis=(1, 2))


def calibrate_image_threshold(pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, float]:
    """Pick the threshold (score >= thr means FORGED) maximising balanced accuracy."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Calibration needs both tampered and authentic scores")
    candidates = np.unique(np.concatenate([pos, neg]))
    best_thr, best_bal = float(candidates[0]), -1.0
    for thr in candidates:
        tpr = float(np.mean(pos >= thr))
        tnr = float(np.mean(neg < thr))
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal:
            best_thr, best_bal = float(thr), bal
    return best_thr, best_bal


def image_level_metrics(
    pos_scores: np.ndarray, neg_scores: np.ndarray, threshold: float
) -> Dict[str, float]:
    """AUC (threshold-free) and accuracy / balanced accuracy at ``threshold``."""
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    pred = scores >= threshold
    tpr = float(np.mean(pred[labels == 1]))
    tnr = float(np.mean(~pred[labels == 0]))
    auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float('nan')
    return {
        'AUC': auc,
        'Accuracy': float(np.mean(pred == labels.astype(bool))),
        'BalancedAccuracy': 0.5 * (tpr + tnr),
        'threshold': float(threshold),
    }


# ----------------------------------------------------------------------------
# End-to-end training
# ----------------------------------------------------------------------------

def train_model(
    pipe: ForensicPipeline,
    tp_train: Sequence[Sample],
    au_train: Sequence[str],
    block_candidates: Sequence[int] = DEFAULT_BLOCK_CANDIDATES,
    noise_candidates: Sequence[int] = DEFAULT_NOISE_CANDIDATES,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    sharpness: float = SHARPNESS,
    seed: int = DEFAULT_SEED,
    size: int = DOWNSAMPLE_SIZE,
) -> Tuple[ForensicModel, Dict[str, Any]]:
    """Search block sizes, fit weights and tau on all tampered training samples,
    then calibrate the image threshold on tampered (label 1) vs authentic (label 0) training images.
    """
    fit_s, val_s = split_fit_val(tp_train)
    fit_kwargs = dict(epochs=epochs, lr=lr, sharpness=sharpness, seed=seed)
    best_cfg, search_rows = search_block_size(
        pipe, fit_s, val_s, block_candidates, noise_candidates, **fit_kwargs)

    train_ds = build_dataset(pipe, tp_train, best_cfg, size=size)
    fit = fit_weights(train_ds, None, **fit_kwargs)
    w = fit.weight_vector()

    pos_scores = image_scores(train_ds, w, fit.tau)
    au_ds = build_dataset(pipe, au_train, best_cfg, size=size, with_gt=False)
    neg_scores = image_scores(au_ds, w, fit.tau)
    image_thr, bal_acc = calibrate_image_threshold(pos_scores, neg_scores)

    chosen = next(r for r in search_rows
                  if r['block_size'] == best_cfg.block_size
                  and r['noise_block_size'] == best_cfg.noise_block_size)
    model = ForensicModel(
        weights=fit.weights,
        block_size=best_cfg.block_size,
        noise_block_size=best_cfg.noise_block_size,
        pixel_threshold=fit.tau,
        image_threshold=image_thr,
        image_score_name=IMAGE_SCORE_NAME,
        metadata={
            'trained_on': datetime.date.today().isoformat(),
            'n_train_tampered': len(tp_train),
            'n_train_authentic': len(au_train),
            'n_fit_tampered': len(fit_s),
            'n_val_tampered': len(val_s),
            'downsample_size': size,
            'epochs': epochs,
            'learning_rate': lr,
            'sharpness': sharpness,
            'seed': seed,
            'val_f1_learned_at_chosen_block': chosen['val_f1_learned'],
            'val_f1_otsu_at_chosen_block': chosen['val_f1_otsu'],
            'train_f1_learned_final': fit.history[-1]['train_f1_learned'],
            'train_f1_otsu_final': fit.history[-1]['train_f1_otsu'],
            'image_calibration_balanced_accuracy': bal_acc,
        },
    )
    report = {
        'history': fit.history,
        'search': search_rows,
        'chosen_config': dataclasses.asdict(best_cfg),
        'image_calibration': {'threshold': image_thr, 'balanced_accuracy': bal_acc},
    }
    return model, report


def evaluate_model(
    pipe: ForensicPipeline,
    model: ForensicModel,
    tp_test: Sequence[Sample],
    au_test: Sequence[str],
    size: int = DOWNSAMPLE_SIZE,
) -> Dict[str, Any]:
    """Held-out evaluation: image-level AUC/accuracy and pixel-level hard F1 on tampered test images."""
    cfg = model.detector_config()
    w = np.array([model.weights.get(m, 0.0) for m in METHODS], dtype=np.float64)
    w = w / w.sum()
    tp_ds = build_dataset(pipe, tp_test, cfg, size=size)
    au_ds = build_dataset(pipe, au_test, cfg, size=size, with_gt=False)
    pos = image_scores(tp_ds, w, model.pixel_threshold)
    neg = image_scores(au_ds, w, model.pixel_threshold)
    image = image_level_metrics(pos, neg, model.image_threshold)
    pixel_learned = pipe.evaluate(tp_test, weights=model.weights, binarize_method='fixed',
                                  threshold=model.pixel_threshold, config=cfg)['summary']
    pixel_otsu = pipe.evaluate(tp_test, weights=model.weights, binarize_method='otsu',
                               config=cfg)['summary']
    return {'image': image, 'pixel_learned_tau': pixel_learned, 'pixel_otsu': pixel_otsu}
