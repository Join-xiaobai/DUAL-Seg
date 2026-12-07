"""
Evaluation metrics for multi-rater medical image segmentation and calibration:
- Consensus & Multi-Rater Dice
- Physical-scale Surface Metrics: HD95 (mm) and NSD @ tolerance (mm)
- Generalized Energy Distance (GED) for multi-rater probabilistic segmentation
- Expected Calibration Error (ECE) & Brier Score
- Selective Prediction (Risk-Coverage AUC / AURC)
"""

import math
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label as cc_label
from scipy.stats import norm
from typing import Dict, List, Optional, Tuple


ORGAN_NAMES = {1: "pancreas", 2: "kidney", 3: "liver"}


def compute_dice_score(pred: np.ndarray, target: np.ndarray, num_classes: int = 4) -> Dict[str, float]:
    """Computes Dice score for each organ class."""
    scores = {}
    for c in range(1, num_classes):
        p_c = (pred == c)
        t_c = (target == c)
        inter = int(np.logical_and(p_c, t_c).sum())
        total = int(p_c.sum()) + int(t_c.sum())
        dice = (2.0 * inter) / (total + 1e-7) if total > 0 else 1.0
        scores[f"dice_{ORGAN_NAMES.get(c, str(c))}"] = float(dice)
    scores["dice_mean"] = float(np.mean(list(scores.values())))
    return scores


def compute_multi_rater_dice(
    pred: np.ndarray,
    raters: np.ndarray,
    num_classes: int = 4,
) -> Dict[str, float]:
    """
    Computes mean Dice of `pred` against all R individual expert annotations.
    Args:
        pred: (D, H, W) integer predicted class map.
        raters: (R, D, H, W) integer expert annotations (R=3 for CURVAS).
    """
    per_rater = [compute_dice_score(pred, raters[r], num_classes=num_classes) for r in range(raters.shape[0])]
    out = {}
    for k in per_rater[0].keys():
        out[f"mr_{k}"] = float(np.mean([d[k] for d in per_rater]))
    return out


def _binary_surface_distances(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes directed Euclidean surface distances (a->b and b->a) in millimeters.
    Crops to the union bounding box (+2 voxel pad) for ~10x speedup on full-body CT.
    """
    union = mask_a | mask_b
    z_idx = np.flatnonzero(np.any(union, axis=(1, 2)))
    y_idx = np.flatnonzero(np.any(union, axis=(0, 2)))
    x_idx = np.flatnonzero(np.any(union, axis=(0, 1)))

    D, H, W = mask_a.shape
    z0, z1 = max(0, int(z_idx[0]) - 2), min(D, int(z_idx[-1]) + 3)
    y0, y1 = max(0, int(y_idx[0]) - 2), min(H, int(y_idx[-1]) + 3)
    x0, x1 = max(0, int(x_idx[0]) - 2), min(W, int(x_idx[-1]) + 3)

    a = mask_a[z0:z1, y0:y1, x0:x1]
    b = mask_b[z0:z1, y0:y1, x0:x1]

    surf_a = a ^ binary_erosion(a)
    surf_b = b ^ binary_erosion(b)
    if not np.any(surf_a):
        surf_a = a
    if not np.any(surf_b):
        surf_b = b

    dt_b = distance_transform_edt(~surf_b, sampling=spacing_zyx)
    dt_a = distance_transform_edt(~surf_a, sampling=spacing_zyx)
    return dt_b[surf_a], dt_a[surf_b]


def compute_surface_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    spacing_zyx: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    num_classes: int = 4,
    nsd_tolerance_mm: float = 2.0,
) -> Dict[str, Optional[float]]:
    """
    Computes physical-scale 95th-percentile Hausdorff Distance (HD95, mm) and
    Normalized Surface Dice (NSD @ tolerance_mm) for each foreground organ.
    Skips NaN/empty organs gracefully when computing mean.
    """
    out: Dict[str, Optional[float]] = {}
    hd95_vals: List[float] = []
    nsd_vals: List[float] = []

    for c in range(1, num_classes):
        name = ORGAN_NAMES.get(c, str(c))
        p_c = (pred == c)
        t_c = (target == c)
        p_any = bool(np.any(p_c))
        t_any = bool(np.any(t_c))

        if (not p_any) and (not t_any):
            out[f"hd95_{name}"] = 0.0
            out[f"nsd_{name}"] = 1.0
            hd95_vals.append(0.0)
            nsd_vals.append(1.0)
            continue
        if (not p_any) or (not t_any):
            # Missing organ or pure false positive: NSD = 0.0, HD95 undefined (skip in finite mean or cap)
            out[f"hd95_{name}"] = None
            out[f"nsd_{name}"] = 0.0
            nsd_vals.append(0.0)
            continue

        d_ab, d_ba = _binary_surface_distances(p_c, t_c, spacing_zyx)
        all_d = np.concatenate([d_ab, d_ba])
        hd95 = float(np.percentile(all_d, 95))
        nsd = float(
            ((d_ab <= nsd_tolerance_mm).sum() + (d_ba <= nsd_tolerance_mm).sum())
            / max(len(d_ab) + len(d_ba), 1)
        )
        out[f"hd95_{name}"] = hd95
        out[f"nsd_{name}"] = nsd
        hd95_vals.append(hd95)
        nsd_vals.append(nsd)

    out["hd95_mean"] = float(np.mean(hd95_vals)) if hd95_vals else None
    out["nsd_mean"] = float(np.mean(nsd_vals)) if nsd_vals else 0.0
    return out


def _multiclass_iou_distance(mask_a: np.ndarray, mask_b: np.ndarray, num_classes: int = 4) -> float:
    """Computes mean foreground (1 - IoU) distance between two multi-class masks."""
    dists = []
    for c in range(1, num_classes):
        a = (mask_a == c)
        b = (mask_b == c)
        union = int(np.logical_or(a, b).sum())
        if union == 0:
            dists.append(0.0)
        else:
            inter = int(np.logical_and(a, b).sum())
            dists.append(1.0 - inter / union)
    return float(np.mean(dists))


def compute_ged(
    pred_samples: np.ndarray,
    raters: np.ndarray,
    num_classes: int = 4,
) -> float:
    """
    Computes Generalized Energy Distance (GED^2):
      GED^2 = 2 * E[d(S, Y)] - E[d(S, S')] - E[d(Y, Y')]
    where d is mean foreground (1 - IoU) distance.

    Args:
        pred_samples: (M, D, H, W) predicted segmentation samples (M=1 for deterministic argmax,
                      or M>=2 for stochastic/probabilistic predictions).
        raters: (R, D, H, W) ground-truth expert masks.
    """
    if pred_samples.ndim == 3:
        pred_samples = pred_samples[None, ...]
    M = pred_samples.shape[0]
    R = raters.shape[0]

    d_sy = [
        _multiclass_iou_distance(pred_samples[i], raters[j], num_classes)
        for i in range(M)
        for j in range(R)
    ]
    d_ss = [
        _multiclass_iou_distance(pred_samples[i], pred_samples[j], num_classes)
        for i in range(M)
        for j in range(M)
    ]
    d_yy = [
        _multiclass_iou_distance(raters[i], raters[j], num_classes)
        for i in range(R)
        for j in range(R)
    ]
    ged_sq = 2.0 * float(np.mean(d_sy)) - float(np.mean(d_ss)) - float(np.mean(d_yy))
    return float(max(0.0, ged_sq))


def compute_ece(probs: np.ndarray, targets: np.ndarray, num_bins: int = 15) -> float:
    """Computes Expected Calibration Error across prediction confidence bins."""
    confidences = np.max(probs, axis=0)  # (Z, Y, X)
    predictions = np.argmax(probs, axis=0)
    accuracies = (predictions == targets)

    conf_flat = confidences.ravel()
    acc_flat = accuracies.ravel()

    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    total_voxels = len(conf_flat)

    for i in range(num_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (conf_flat > bin_lower) & (conf_flat <= bin_upper)
        bin_size = mask.sum()
        if bin_size > 0:
            bin_acc = acc_flat[mask].mean()
            bin_conf = conf_flat[mask].mean()
            ece += (bin_size / total_voxels) * np.abs(bin_acc - bin_conf)

    return float(ece)


def compute_brier_score(probs: np.ndarray, targets_onehot: np.ndarray) -> float:
    """Computes Brier Score: Mean squared error of predicted probabilities."""
    return float(np.mean(np.sum((probs - targets_onehot) ** 2, axis=0)))


def apply_lcc_postprocessing(
    pred: np.ndarray,
    max_components: Optional[Dict[int, int]] = None,
    min_rel_ratio: float = 0.05,
) -> np.ndarray:
    """
    Standard anatomical largest connected component (LCC) filtering for abdominal organs:
    - Class 1 (pancreas): keep top-1 connected component
    - Class 2 (kidney): keep up to top-2 connected components (bilateral; discard <5% specks)
    - Class 3 (liver): keep top-1 connected component
    """
    if max_components is None:
        max_components = {1: 1, 2: 2, 3: 1}

    cleaned = np.zeros_like(pred)
    for c, keep_k in max_components.items():
        mask = (pred == c)
        if not np.any(mask):
            continue
        labeled, num_features = cc_label(mask)
        if num_features == 0:
            continue
        counts = np.bincount(labeled.ravel())[1:]  # skip label 0
        order = np.argsort(counts)[::-1]
        largest = float(counts[order[0]])
        selected = []
        for idx in order[:keep_k]:
            if float(counts[idx]) >= min_rel_ratio * largest:
                selected.append(int(idx) + 1)
        if selected:
            keep_mask = np.isin(labeled, selected)
            cleaned[keep_mask] = c
    return cleaned


def compute_curvas_consensus_dice(
    pred: np.ndarray,
    probs: np.ndarray,
    raters: np.ndarray,
    num_classes: int = 4,
) -> Dict[str, float]:
    """
    Official CURVAS Consensus-Region Dice & Consensus Confidence:
    Excludes dissensus voxels (where the 3 raters disagree) and evaluates Dice strictly
    on unanimous consensus voxels.
    """
    out = {}
    dices = []
    confs = []
    for c in range(1, num_classes):
        name = ORGAN_NAMES.get(c, str(c))
        organ_gt = (raters == c)
        organ_bg = (raters != c)
        cons_fg = np.all(organ_gt, axis=0)
        cons_bg = np.all(organ_bg, axis=0)
        cons_mask = cons_fg | cons_bg  # exclude dissensus voxels

        p_c = (pred == c) & cons_mask
        t_c = cons_fg & cons_mask
        inter = int(np.logical_and(p_c, t_c).sum())
        total = int(p_c.sum()) + int(t_c.sum())
        dice = (2.0 * inter) / (total + 1e-7) if total > 0 else 1.0
        out[f"curvas_cons_dice_{name}"] = float(dice)
        dices.append(dice)

        mean_fg_p = float(probs[c][cons_fg].mean()) if np.any(cons_fg) else 1.0
        mean_bg_p = float(probs[c][cons_bg].mean()) if np.any(cons_bg) else 0.0
        conf = 0.5 * ((1.0 - mean_bg_p) + mean_fg_p)
        out[f"curvas_cons_conf_{name}"] = float(conf)
        confs.append(conf)

    out["curvas_cons_dice_mean"] = float(np.mean(dices))
    out["curvas_cons_conf_mean"] = float(np.mean(confs))
    return out


def compute_curvas_volume_crps(
    probs: np.ndarray,
    pred: np.ndarray,
    raters: np.ndarray,
    spacing_zyx: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    num_classes: int = 4,
) -> Dict[str, float]:
    """
    Official CURVAS Probabilistic Volume CRPS & Organ Volume Error (in mL).
    Fits Gaussian N(mu_V, sigma_V^2) to the 3 expert organ volumes and computes exact
    analytical CRPS(V_hat; N(mu_V, sigma_V^2)) where V_hat = sum(prob_c) * voxel_vol_ml.
    Also computes absolute (mL) and relative (%) volume errors against the 3-rater mean.
    """
    voxel_vol_ml = float(np.prod(spacing_zyx)) / 1000.0
    out = {}
    crps_vals, abs_err_vals, rel_err_vals = [], [], []

    for c in range(1, num_classes):
        name = ORGAN_NAMES.get(c, str(c))
        gt_vols = [float((raters[r] == c).sum()) * voxel_vol_ml for r in range(raters.shape[0])]
        mu_v = float(np.mean(gt_vols))
        sd_v = float(np.std(gt_vols))

        prob_vol = float(probs[c].sum()) * voxel_vol_ml
        hard_vol = float((pred == c).sum()) * voxel_vol_ml

        # Exact closed-form CRPS for point forecast prob_vol against N(mu_v, sd_v^2)
        if sd_v <= 1e-6:
            crps_ml = abs(prob_vol - mu_v)
        else:
            z = (prob_vol - mu_v) / sd_v
            crps_ml = float(sd_v * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi)))
            crps_ml = max(0.0, crps_ml)

        abs_err = abs(prob_vol - mu_v)
        rel_err = (abs_err / max(mu_v, 1e-3)) * 100.0

        out[f"crps_ml_{name}"] = float(crps_ml)
        out[f"vol_err_ml_{name}"] = float(abs_err)
        out[f"vol_err_pct_{name}"] = float(rel_err)
        out[f"vol_pred_prob_ml_{name}"] = float(prob_vol)
        out[f"vol_pred_hard_ml_{name}"] = float(hard_vol)
        out[f"vol_gt_mean_ml_{name}"] = float(mu_v)

        crps_vals.append(crps_ml)
        abs_err_vals.append(abs_err)
        rel_err_vals.append(rel_err)

    out["crps_ml_mean"] = float(np.mean(crps_vals))
    out["vol_err_ml_mean"] = float(np.mean(abs_err_vals))
    out["vol_err_pct_mean"] = float(np.mean(rel_err_vals))
    return out


def compute_multirater_ece(
    probs: np.ndarray,
    raters: np.ndarray,
    num_bins: int = 50,
) -> float:
    """Official CURVAS Multi-Rater ECE: mean ECE across the 3 individual raters (50 bins)."""
    eces = [compute_ece(probs, raters[r], num_bins=num_bins) for r in range(raters.shape[0])]
    return float(np.mean(eces))


def compute_risk_coverage(risk_scores: np.ndarray, errors: np.ndarray, num_points: int = 50) -> Dict[str, float]:
    """
    Computes Risk-Coverage curve and AURC (Area Under Risk-Coverage curve).
    Errors: binary array where 1 = error (misclassified voxel / case).
    Risk scores: predicted uncertainty (U_A or U_D).
    """
    order = np.argsort(risk_scores.ravel())  # sort ascending (lowest risk first)
    sorted_errors = errors.ravel()[order]
    n = len(sorted_errors)

    coverages = np.linspace(0.1, 1.0, num_points)
    risks = []
    for cov in coverages:
        k = int(cov * n)
        selected_errors = sorted_errors[:k]
        risk = selected_errors.mean() if k > 0 else 0.0
        risks.append(risk)

    aurc = float(np.trapz(risks, coverages))
    return {
        "aurc": aurc,
        "risk_at_80_cov": float(risks[int(0.8 * num_points)]),
        "risk_at_100_cov": float(risks[-1]),
    }
