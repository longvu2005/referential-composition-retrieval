"""TRAIN-only calibration of identity confidence, its fallback and the Bound Hybrid
Context scale.
"""

from __future__ import annotations

from statistics import median

import numpy as np
import torch
from torch import Tensor

from rcr.common.albums import album_bucket
from rcr.whoweave.coarse.contracts import CONFIDENCE_FEATURES

CALIBRATION_TRAINING_KEYS = (
    "confidence_l2",
    "diagnostic_album_modulus",
    "fallback_margin_floor",
    "context_scale_floor",
    "min_context_candidates",
)


def calibration_training_settings(settings: dict) -> dict:
    """Validate TRAIN confidence, fallback-margin and Bound Hybrid Context-scale
    settings.
    """
    if not isinstance(settings, dict) or set(settings) != set(
        CALIBRATION_TRAINING_KEYS
    ):
        raise ValueError(
            "coarse.train.calibration requires exactly "
            + ", ".join(CALIBRATION_TRAINING_KEYS)
        )
    for key in ("confidence_l2", "fallback_margin_floor", "context_scale_floor"):
        value = settings[key]
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise ValueError(f"coarse.train.calibration.{key} must be nonnegative")
    for key in ("diagnostic_album_modulus", "min_context_candidates"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(
                f"coarse.train.calibration.{key} must be a positive integer"
            )
    return dict(settings)


def link_labels(
    groups: list, reference_labels: Tensor, sources: Tensor, target_labels: Tensor
) -> Tensor:
    """1 when both reference and target links carry the required single IDs.

    Unknown (unaligned) detections stay unlabeled (-1).
    """
    labels = torch.full((len(target_labels),), -1, dtype=torch.int8)
    if not all(len(group) == 1 for group in groups):
        return labels
    expected = torch.cat(groups)
    owners = reference_labels[sources]
    known = target_labels.gt(0).all(1) & owners.gt(0).all()
    same = target_labels.eq(expected).all(1) & owners.eq(expected).all()
    labels[known] = same[known].to(labels.dtype)
    return labels


def _batch(rows, modulus):
    x, y, weight, diagnostic = [], [], [], []
    for row in rows:
        known = row["label"] >= 0
        if not known.any():
            continue
        w = torch.ones(int(known.sum())) / int(known.sum())
        include = album_bucket(row["album"], modulus)
        x.append(row["x"][known].double())
        y.append(row["label"][known].double())
        weight.append(w.double())
        diagnostic.append(torch.full_like(w, include, dtype=torch.bool))
    if not x:
        raise ValueError("no labeled TRAIN candidates for identity confidence")
    return tuple(torch.cat(z).detach().numpy() for z in (x, y, weight, diagnostic))


def fit_identity_confidence(rows: list[dict], penalty: float, modulus: int) -> dict:
    """L2 logistic on six features, balanced per query and class.

    Albums whose hash falls in the diagnostic bucket are held out from the fit
    and report the calibration AUC.
    """
    from scipy.optimize import minimize
    from scipy.special import expit
    from scipy.stats import rankdata

    x, y, weight, diagnostic = _batch(rows, modulus)
    fit_mask = ~diagnostic
    train_x, train_y, w = x[fit_mask], y[fit_mask], weight[fit_mask]
    if not ((train_y == 1).any() and (train_y == 0).any()):
        raise ValueError("TRAIN confidence fit needs correct and incorrect links")
    center, scale = train_x.mean(0), train_x.std(0).clip(0.02)
    train_x = np.c_[(train_x - center) / scale, np.ones(len(train_x))]
    class_mass = np.where(train_y == 1, w[train_y == 1].sum(), w[train_y == 0].sum())
    w = w / class_mass
    w = w / w.sum()
    reg = np.r_[[penalty] * (train_x.shape[1] - 1), 0.0]

    def loss(beta):
        logit = train_x @ beta
        objective = (
            w @ (np.logaddexp(0, logit) - train_y * logit) + 0.5 * (reg * beta) @ beta
        )
        grad = train_x.T @ (w * (expit(logit) - train_y)) + reg * beta
        return objective, grad

    solved = minimize(loss, np.zeros(train_x.shape[1]), jac=True, method="L-BFGS-B")
    if not solved.success:
        raise RuntimeError(solved.message)
    coef, bias = solved.x[:-1], solved.x[-1]
    target = y[diagnostic] == 1
    auc = None
    if target.any() and not target.all():
        likelihood = expit(((x[diagnostic] - center) / scale) @ coef + bias)
        pos, neg = int(target.sum()), int((~target).sum())
        auc = float(
            (rankdata(likelihood)[target].sum() - pos * (pos + 1) / 2) / (pos * neg)
        )
    return {
        "features": list(CONFIDENCE_FEATURES),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coef": coef.tolist(),
        "bias": float(bias),
        "train_known": int(fit_mask.sum()),
        "calibration_known": int(diagnostic.sum()),
        "calibration_positive": int(target.sum()),
        "calibration_auc": auc,
    }


def fit_fallback_margin(gaps: list[float], floor: float) -> float:
    """Median similarity gap of correct complete links, floored."""
    if not gaps:
        raise ValueError("no correct complete TRAIN links for the fallback margin")
    return max(floor, median(gaps))


def fit_hybrid_context_scale(
    bound_context_scores: Tensor, support: Tensor, min_candidates: int, floor: float
) -> tuple[float, int]:
    """Median per-query IQR of bound hybrid H on TRAIN, floored."""
    spreads = []
    for h, use in zip(bound_context_scores, support, strict=True):
        if use.sum() >= min_candidates:
            q25, q75 = h[use].quantile(h.new_tensor([0.25, 0.75]))
            spreads.append((q75 - q25).item())
    if not spreads:
        raise ValueError("Missing supported TRAIN context to fit a shared hybrid scale")
    return max(median(spreads), floor), len(spreads)
