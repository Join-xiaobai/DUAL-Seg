"""
Comprehensive Patient-Level Nested Cross-Fitting Calibration & Reliability Audit
for DUAL-Seg v3 across all 90 CURVAS CT patients (5 folds x 18 unseen patients).

Addresses every methodological requirement of rigorous medical probability calibration:
1. Nested Cross-Fitting (zero-leakage within each outer fold's 18 unseen patients):
   - Baseline single 9/9 split (45 evaluated patients across 5 folds)
   - Nested 3-Fold Cross-Fitting (12 fit / 6 eval x 3 rotations = 90/90 patients)
   - Nested Leave-One-Patient-Out (LOPO) Cross-Fitting (17 fit / 1 eval x 18 = 90/90 patients)
   - Outer 5-Fold Pooled Cross-Fitting sensitivity check (72 OOF fit / 18 eval = 90/90 patients)
2. Patient-Level Statistical Inference (avoiding spatially correlated voxel-i.i.d. fallacy):
   - Every metric (ECE, Brier Score, NLL) computed per patient first and summarized across N=90 patients
   - Patient-level Cluster Bootstrap (B=2000 whole-patient resamples) for 95% CIs on all metrics
     and on every Reliability Diagram bin
   - Paired patient-level Wilcoxon signed-rank tests (Raw vs Calibrated, N=90)
   - Explicit contrast of valid patient-cluster bootstrap CI width vs naive voxel-i.i.d. binomial CI width
3. Complete Proper Scoring Rules:
   - ECE, Brier Score, and Negative Log-Likelihood (NLL), both raw and calibrated
4. Per-Organ Calibration Breakdown (Pancreas, Kidney, Liver separately):
   - Per-organ multi-rater segmentation probability calibration within each organ's local support ROI
     (preventing air/background voxels from artificially deflating ECE/Brier/NLL)
   - Whole-volume 4-class segmentation ECE, Brier, and NLL
   - Organ-stratified U_A and U_D calibration (Pancreas, Kidney, Liver)
5. Publication-ready Reliability Diagram bin data (10 uniform bins + cluster bootstrap 95% CI bands).
"""

import os
import sys
import json
import time
import yaml
import argparse
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import wilcoxon, spearmanr

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.calibration.gate4_evaluation import (
    PlattTemperatureScaler,
    apply_unseen_eval_shift,
    _load_model_from_ckpt,
)
from src.datasets.curvas_dataset import CURVASFullVolumeDataset
from src.utils.sliding_window import sliding_window_inference_3d


ORGAN_MAP = {1: "pancreas", 2: "kidney", 3: "liver"}
UNSEEN_SHIFTS = [
    "rician_noise",
    "sinusoidal_bias",
    "anisotropic_z_blur",
    "severe_contrast_noise",
    "localized_artifact",
]


def binary_metrics_and_bins(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10):
    """
    Computes binary ECE, Brier Score, NLL, and per-bin sufficient statistics.
    Supports both hard binary targets {0, 1} and multi-rater soft probabilities in [0, 1].
    For multi-rater soft targets q = (1/R) sum y_r, note:
      - Expected binary NLL = -mean(q log p + (1-q) log(1-p)) == (1/R) sum BCE(p, y_r)
      - Expected binary Brier = mean((p - q)^2 + q*(1-q)) == (1/R) sum (p - y_r)^2
    """
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    q = targets.astype(np.float64)
    n = len(p)
    if n == 0:
        return {
            "n": 0,
            "ece": np.nan,
            "brier": np.nan,
            "brier_soft": np.nan,
            "nll": np.nan,
            "bin_counts": np.zeros(n_bins, dtype=np.int64),
            "bin_sum_p": np.zeros(n_bins, dtype=np.float64),
            "bin_sum_q": np.zeros(n_bins, dtype=np.float64),
        }

    brier_soft = float(np.mean((p - q) ** 2))
    # Exact expected Brier over individual binary rater outcomes y_r in {0,1} with mean q
    brier_expected = float(np.mean((p - q) ** 2 + q * (1.0 - q)))
    nll = float(-np.mean(q * np.log(p) + (1.0 - q) * np.log(1.0 - p)))

    bin_idx = np.clip((p * n_bins).astype(np.int64), 0, n_bins - 1)
    bin_counts = np.bincount(bin_idx, minlength=n_bins).astype(np.int64)
    bin_sum_p = np.bincount(bin_idx, weights=p, minlength=n_bins).astype(np.float64)
    bin_sum_q = np.bincount(bin_idx, weights=q, minlength=n_bins).astype(np.float64)

    ece = 0.0
    for b in range(n_bins):
        if bin_counts[b] > 0:
            ece += (bin_counts[b] / n) * abs((bin_sum_q[b] / bin_counts[b]) - (bin_sum_p[b] / bin_counts[b]))

    return {
        "n": int(n),
        "ece": float(ece),
        "brier": brier_expected,
        "brier_soft": brier_soft,
        "nll": nll,
        "bin_counts": bin_counts,
        "bin_sum_p": bin_sum_p,
        "bin_sum_q": bin_sum_q,
    }


def multiclass_whole_volume_metrics(probs: np.ndarray, soft_label: np.ndarray, raters: np.ndarray, n_bins: int = 15):
    """
    Computes exact whole-volume 4-class segmentation ECE, multi-rater expected Brier, and multi-rater expected NLL.
    probs: (4, D, H, W)
    soft_label: (4, D, H, W)
    raters: (3, D, H, W) uint8
    """
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0)
    p = p / np.sum(p, axis=0, keepdims=True)
    q = soft_label.astype(np.float64)

    # Multi-rater expected NLL = (1/3) sum_r (-log p[y_r]) == -sum_c q_c log p_c
    nll = float(-np.mean(np.sum(q * np.log(np.clip(p, 1e-7, 1.0)), axis=0)))

    # Multi-rater expected multiclass Brier = (1/3) sum_r sum_c (p_c - 1[y_r=c])^2
    # = sum_c p_c^2 - 2 sum_c p_c q_c + 1
    brier_mr = float(np.mean(np.sum(p ** 2, axis=0) - 2.0 * np.sum(p * q, axis=0) + 1.0))

    # Confidence ECE against majority consensus (matching evaluate_fullvol.py)
    conf = np.max(p, axis=0).ravel()
    pred = np.argmax(p, axis=0).ravel()
    cons = np.argmax(q, axis=0).ravel()
    acc = (pred == cons).astype(np.float64)
    bin_idx = np.clip((conf * n_bins).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins)
    sum_c = np.bincount(bin_idx, weights=conf, minlength=n_bins)
    sum_a = np.bincount(bin_idx, weights=acc, minlength=n_bins)
    total = float(len(conf))
    ece = 0.0
    for b in range(n_bins):
        if counts[b] > 0:
            ece += (counts[b] / total) * abs((sum_a[b] / counts[b]) - (sum_c[b] / counts[b]))

    # Multi-rater ECE across 3 raters (15 bins)
    mr_eces = []
    for r in range(raters.shape[0]):
        acc_r = (pred == raters[r].ravel()).astype(np.float64)
        sum_ar = np.bincount(bin_idx, weights=acc_r, minlength=n_bins)
        ece_r = 0.0
        for b in range(n_bins):
            if counts[b] > 0:
                ece_r += (counts[b] / total) * abs((sum_ar[b] / counts[b]) - (sum_c[b] / counts[b]))
        mr_eces.append(ece_r)

    return {
        "ece": float(ece),
        "mr_ece_15bin": float(np.mean(mr_eces)),
        "brier": brier_mr,
        "nll": nll,
    }


def fit_multiclass_temperature(logits_list, soft_list) -> float:
    """Fits single scalar temperature T > 0 minimizing multi-rater cross-entropy NLL."""
    logits = np.concatenate(logits_list, axis=0).astype(np.float64)  # (N, 4)
    soft = np.concatenate(soft_list, axis=0).astype(np.float64)      # (N, 4)

    def loss_fn(params):
        t = float(params[0])
        scaled = logits / max(t, 1e-3)
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        log_z = np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        log_p = scaled - log_z
        return float(-np.mean(np.sum(soft * log_p, axis=1)))

    res = minimize(loss_fn, [1.0], bounds=[(0.1, 10.0)], method="L-BFGS-B")
    return float(res.x[0])


def collect_fold_cache(fold: int, ckpt_path: str, config_path: str, cache_path: str, device: torch.device,
                       sw_batch_size: int = 2, voxels_per_patient: int = 20000, seg_sample_per_organ: int = 4000):
    """Runs full-volume inference for one fold's 18 unseen patients and caches compact per-patient arrays."""
    if os.path.exists(cache_path):
        print(f"[Fold {fold}] Cache already exists at {cache_path}, skipping inference.", flush=True)
        return

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    val_cases = sorted(data_cfg["val_cases"])
    patch_size = tuple(data_cfg.get("patch_size", [64, 128, 128]))
    sw_overlap = float(data_cfg.get("sw_overlap", 0.5))
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")

    model = _load_model_from_ckpt(ckpt_path, device)
    fv_ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=val_cases, cache_in_ram=False)
    print(f"[Fold {fold}] Running full-volume inference on {len(fv_ds)} unseen patients (sw_batch={sw_batch_size})...", flush=True)

    t0 = time.time()
    rng = np.random.RandomState(1000 + fold)
    save_dict = {"fold": np.array(fold, dtype=np.int32), "case_ids": np.array(val_cases)}

    per_patient_seg_meta = {}

    with torch.no_grad():
        for c_idx in range(len(fv_ds)):
            tc = time.time()
            item = fv_ds[c_idx]
            case_id = item["case_id"]
            vol_cpu = item["image"].unsqueeze(0)
            consensus = item["consensus"].numpy()
            soft_label = item["soft_label"].numpy()     # (4, D, H, W)
            raters = item["raters"].numpy()             # (3, D, H, W)
            rater_entropy = item["rater_entropy"].numpy()

            out_c = sliding_window_inference_3d(
                model, vol_cpu, patch_size=patch_size, overlap=sw_overlap,
                sw_batch_size=sw_batch_size, device=device, use_amp=(device.type == "cuda"),
            )
            seg_logits = out_c["seg_logits"].numpy()
            seg_probs = out_c["seg_probs"].numpy()
            ua_c = out_c["u_a_map"].numpy()
            ua_log_c = out_c["u_a_logits"].numpy()
            ud_c = out_c["u_d_map"].numpy()
            ud_log_c = out_c["u_d_logits"].numpy()

            # 1. Exact full-volume whole-body and per-organ segmentation calibration stats
            wv_stats = multiclass_whole_volume_metrics(seg_probs, soft_label, raters, n_bins=15)
            organ_stats = {}
            seg_logits_samples = []
            seg_soft_samples = []
            seg_organ_tag_samples = []

            for c_id, oname in ORGAN_MAP.items():
                p_c = seg_probs[c_id]
                q_c = soft_label[c_id]
                # Organ local support ROI: any rater labeled organ OR predicted prob >= 0.01
                support = (q_c > 0.0) | (p_c >= 0.01)
                m_res = binary_metrics_and_bins(p_c[support], q_c[support], n_bins=10)
                organ_stats[oname] = {
                    "n_voxels": m_res["n"],
                    "ece": m_res["ece"],
                    "brier": m_res["brier"],
                    "brier_soft": m_res["brier_soft"],
                    "nll": m_res["nll"],
                    "bin_counts": m_res["bin_counts"].tolist(),
                    "bin_sum_p": m_res["bin_sum_p"].tolist(),
                    "bin_sum_q": m_res["bin_sum_q"].tolist(),
                }
                # Sample logits within organ support for nested temperature-scaling check
                sup_idx = np.flatnonzero(support.ravel())
                if len(sup_idx) > 0:
                    take = min(seg_sample_per_organ, len(sup_idx))
                    chosen = rng.choice(sup_idx, size=take, replace=False) if len(sup_idx) > take else sup_idx
                    sl_flat = seg_logits.reshape(4, -1)[:, chosen].T.astype(np.float16)
                    sq_flat = soft_label.reshape(4, -1)[:, chosen].T.astype(np.float16)
                    seg_logits_samples.append(sl_flat)
                    seg_soft_samples.append(sq_flat)
                    seg_organ_tag_samples.append(np.full(len(chosen), c_id, dtype=np.uint8))

            per_patient_seg_meta[case_id] = {
                "whole_volume": wv_stats,
                "per_organ": organ_stats,
            }

            # 2. Gate-4 clean + 5 unseen shifts sampled voxels (strictly identical mask & shift seeds)
            sample_mask = (consensus > 0) | (rater_entropy > 0.05) | (rng.rand(*consensus.shape) < 0.005)
            amb_bin = (rater_entropy > 0.15).astype(np.uint8)
            org_sel = consensus[sample_mask].astype(np.uint8)

            ua_log_clean = ua_log_c[sample_mask].astype(np.float32)
            ud_log_clean = ud_log_c[sample_mask].astype(np.float32)
            amb_clean = amb_bin[sample_mask]

            # Per shift: take balanced clean + shifted voxels (total ~voxels_per_patient across 5 shifts)
            per_view_quota = voxels_per_patient // (2 * len(UNSEEN_SHIFTS))  # 2000 clean + 2000 shifted per shift
            n_sel = len(ua_log_clean)

            p_ua_log, p_ud_log, p_amb, p_shift, p_org = [], [], [], [], []
            for s_idx, shift_name in enumerate(UNSEEN_SHIFTS):
                # Clean view subsample
                if n_sel > per_view_quota:
                    idx_c = rng.choice(n_sel, size=per_view_quota, replace=False)
                else:
                    idx_c = np.arange(n_sel)
                p_ua_log.append(ua_log_clean[idx_c])
                p_ud_log.append(ud_log_clean[idx_c])
                p_amb.append(amb_clean[idx_c])
                p_shift.append(np.zeros(len(idx_c), dtype=np.uint8))
                p_org.append(org_sel[idx_c])

                # Shifted view
                shifted_vol, shift_gt_mask = apply_unseen_eval_shift(
                    vol_cpu, shift_name, seed=5000 + c_idx * 10 + s_idx
                )
                out_s = sliding_window_inference_3d(
                    model, shifted_vol, patch_size=patch_size, overlap=sw_overlap,
                    sw_batch_size=sw_batch_size, device=device, use_amp=(device.type == "cuda"),
                )
                ua_log_s = out_s["u_a_logits"].numpy()[sample_mask].astype(np.float32)
                ud_log_s = out_s["u_d_logits"].numpy()[sample_mask].astype(np.float32)
                sh_s = shift_gt_mask[sample_mask].astype(np.uint8)

                if n_sel > per_view_quota:
                    idx_s = rng.choice(n_sel, size=per_view_quota, replace=False)
                else:
                    idx_s = np.arange(n_sel)
                p_ua_log.append(ua_log_s[idx_s])
                p_ud_log.append(ud_log_s[idx_s])
                p_amb.append(amb_clean[idx_s])
                p_shift.append(sh_s[idx_s])
                p_org.append(org_sel[idx_s])

            save_dict[f"{case_id}__ua_logits"] = np.concatenate(p_ua_log).astype(np.float16)
            save_dict[f"{case_id}__ud_logits"] = np.concatenate(p_ud_log).astype(np.float16)
            save_dict[f"{case_id}__amb"] = np.concatenate(p_amb).astype(np.uint8)
            save_dict[f"{case_id}__shift"] = np.concatenate(p_shift).astype(np.uint8)
            save_dict[f"{case_id}__org"] = np.concatenate(p_org).astype(np.uint8)
            save_dict[f"{case_id}__seg_logits"] = np.concatenate(seg_logits_samples, axis=0)
            save_dict[f"{case_id}__seg_soft"] = np.concatenate(seg_soft_samples, axis=0)
            save_dict[f"{case_id}__seg_org"] = np.concatenate(seg_organ_tag_samples, axis=0)

            print(
                f"  [Fold {fold}] ({c_idx+1:2d}/{len(fv_ds)}) {case_id} done in {time.time()-tc:.1f}s | "
                f"Pancreas ECE={organ_stats['pancreas']['ece']:.4f} "
                f"Kidney ECE={organ_stats['kidney']['ece']:.4f} "
                f"Liver ECE={organ_stats['liver']['ece']:.4f}",
                flush=True,
            )

    save_dict["seg_meta_json"] = np.array(json.dumps(per_patient_seg_meta))
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, **save_dict)
    print(f"[Fold {fold}] Saved cache to {cache_path} in {(time.time()-t0)/60.0:.2f} min.", flush=True)


def patient_cluster_bootstrap_scalar(values: np.ndarray, n_boot: int = 2000, seed: int = 42):
    """Patient-level cluster bootstrap over N unique patients (ignoring NaNs)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "n_patients": int(n),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(arr)),
        "iqr": [float(np.percentile(arr, 25)), float(np.percentile(arr, 75))],
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "boot_se": float(means.std(ddof=1)),
    }


def patient_cluster_bootstrap_reliability(bin_counts_mat: np.ndarray, bin_sum_p_mat: np.ndarray,
                                          bin_sum_q_mat: np.ndarray, n_boot: int = 2000, seed: int = 42):
    """
    Computes Reliability Diagram curves with valid PATIENT-LEVEL CLUSTER BOOTSTRAP 95% CIs
    AND contrasts CI width against naive voxel-i.i.d. binomial CIs.
    Inputs: shape (N_patients, n_bins).
    """
    n_pat, n_bins = bin_counts_mat.shape
    rng = np.random.RandomState(seed)
    boot_idx = rng.randint(0, n_pat, size=(n_boot, n_pat))

    # Patient-weighted bin summary (normalize each patient's total count to 1 so large livers/CTs don't dominate)
    pat_totals = np.maximum(bin_counts_mat.sum(axis=1, keepdims=True), 1.0)
    w_counts = bin_counts_mat / pat_totals
    w_sum_p = bin_sum_p_mat / pat_totals
    w_sum_q = bin_sum_q_mat / pat_totals

    tot_w_c = w_counts.sum(axis=0)
    tot_w_p = w_sum_p.sum(axis=0)
    tot_w_q = w_sum_q.sum(axis=0)
    raw_vox_c = bin_counts_mat.sum(axis=0)

    # Bootstrap replicates of per-bin empirical frequency & mean predicted probability
    b_c = w_counts[boot_idx].sum(axis=1)   # (n_boot, n_bins)
    b_q = w_sum_q[boot_idx].sum(axis=1)
    b_p = w_sum_p[boot_idx].sum(axis=1)

    bins_out = []
    width_ratios = []
    for b in range(n_bins):
        if tot_w_c[b] <= 1e-12:
            bins_out.append({
                "bin": b,
                "bin_center": (b + 0.5) / n_bins,
                "frac_samples": 0.0,
                "n_voxels_raw": 0,
                "mean_pred": None,
                "mean_obs": None,
                "obs_ci95_cluster": [None, None],
                "obs_ci95_naive_voxel": [None, None],
            })
            continue
        mp = float(tot_w_p[b] / tot_w_c[b])
        mq = float(tot_w_q[b] / tot_w_c[b])
        valid = b_c[:, b] > 1e-12
        q_boot = b_q[valid, b] / b_c[valid, b]
        ci_lo, ci_hi = float(np.percentile(q_boot, 2.5)), float(np.percentile(q_boot, 97.5))

        # Naive i.i.d. voxel binomial 95% CI (for methodological contrast)
        se_naive = float(np.sqrt(max(mq * (1.0 - mq), 0.0) / max(raw_vox_c[b], 1)))
        naive_lo = float(max(0.0, mq - 1.96 * se_naive))
        naive_hi = float(min(1.0, mq + 1.96 * se_naive))
        if (naive_hi - naive_lo) > 1e-9:
            width_ratios.append((ci_hi - ci_lo) / (naive_hi - naive_lo))

        bins_out.append({
            "bin": b,
            "bin_center": (b + 0.5) / n_bins,
            "frac_samples": float(tot_w_c[b] / tot_w_c.sum()),
            "n_voxels_raw": int(raw_vox_c[b]),
            "mean_pred": mp,
            "mean_obs": mq,
            "obs_ci95_cluster": [ci_lo, ci_hi],
            "obs_ci95_naive_voxel": [naive_lo, naive_hi],
        })

    # Patient-weighted pooled ECE with cluster bootstrap 95% CI
    ece_boot = []
    for k in range(n_boot):
        c_k = b_c[k]
        tot_k = c_k.sum()
        if tot_k <= 0:
            continue
        m = c_k > 1e-12
        ece_k = float(np.sum((c_k[m] / tot_k) * np.abs((b_q[k, m] / c_k[m]) - (b_p[k, m] / c_k[m]))))
        ece_boot.append(ece_k)
    m0 = tot_w_c > 1e-12
    pooled_ece = float(np.sum((tot_w_c[m0] / tot_w_c.sum()) * np.abs((tot_w_q[m0] / tot_w_c[m0]) - (tot_w_p[m0] / tot_w_c[m0]))))

    return {
        "bins": bins_out,
        "patient_weighted_pooled_ece": pooled_ece,
        "patient_weighted_pooled_ece_ci95": [float(np.percentile(ece_boot, 2.5)), float(np.percentile(ece_boot, 97.5))],
        "median_cluster_vs_naive_ci_width_ratio": float(np.median(width_ratios)) if width_ratios else None,
    }


def run_calibration_protocol(patients_by_fold: dict, protocol: str, head: str):
    """
    Runs one calibration protocol and returns per-patient calibrated probabilities & scalers.
    head in {'ua', 'ud'}.
    protocol in {'split_9_9', 'nested_3fold', 'nested_lopo', 'outer_5fold'}.
    """
    logit_key = f"{head}_logits"
    tgt_key = "amb" if head == "ua" else "shift"

    out_preds = {}  # case_id -> dict(raw_probs, cal_probs, targets, org, T, b)

    if protocol == "outer_5fold":
        all_folds = sorted(patients_by_fold.keys())
        for fk in all_folds:
            fit_logits, fit_tgts = [], []
            for fj in all_folds:
                if fj == fk:
                    continue
                for cid, pdata in patients_by_fold[fj].items():
                    fit_logits.append(pdata[logit_key])
                    fit_tgts.append(pdata[tgt_key])
            scaler = PlattTemperatureScaler().fit(np.concatenate(fit_logits), np.concatenate(fit_tgts))
            for cid, pdata in patients_by_fold[fk].items():
                lg = pdata[logit_key].astype(np.float64)
                raw_p = 1.0 / (1.0 + np.exp(-np.clip(lg, -30.0, 30.0)))
                cal_p = scaler.predict(lg)
                out_preds[cid] = {
                    "fold": fk,
                    "raw_p": raw_p,
                    "cal_p": cal_p,
                    "y": pdata[tgt_key],
                    "org": pdata["org"],
                    "T": scaler.temperature,
                    "b": scaler.bias,
                }
        return out_preds

    for fk, pmap in sorted(patients_by_fold.items()):
        cids = sorted(pmap.keys())
        n = len(cids)
        if protocol == "split_9_9":
            k_split = n // 2
            splits = [(cids[:k_split], cids[k_split:])]
        elif protocol == "nested_3fold":
            # Deterministic 3 inner folds of 6 patients each (12 fit / 6 eval x 3 = 18/18)
            inner_folds = [cids[i::3] for i in range(3)]
            splits = []
            for j in range(3):
                eval_ids = inner_folds[j]
                fit_ids = [c for c in cids if c not in eval_ids]
                splits.append((fit_ids, eval_ids))
        elif protocol == "nested_lopo":
            splits = [([c for c in cids if c != eval_c], [eval_c]) for eval_c in cids]
        else:
            raise ValueError(f"Unknown protocol: {protocol}")

        for fit_ids, eval_ids in splits:
            fit_logits = np.concatenate([pmap[c][logit_key] for c in fit_ids])
            fit_tgts = np.concatenate([pmap[c][tgt_key] for c in fit_ids])
            scaler = PlattTemperatureScaler().fit(fit_logits, fit_tgts)
            for cid in eval_ids:
                pdata = pmap[cid]
                lg = pdata[logit_key].astype(np.float64)
                raw_p = 1.0 / (1.0 + np.exp(-np.clip(lg, -30.0, 30.0)))
                cal_p = scaler.predict(lg)
                out_preds[cid] = {
                    "fold": fk,
                    "raw_p": raw_p,
                    "cal_p": cal_p,
                    "y": pdata[tgt_key],
                    "org": pdata["org"],
                    "T": scaler.temperature,
                    "b": scaler.bias,
                }

    return out_preds


def summarize_head_protocol(out_preds: dict, n_boot: int = 2000):
    """Summarizes per-patient ECE/Brier/NLL, cluster bootstrap 95% CIs, Wilcoxon p-values, reliability bins, and organ breakdown."""
    cids = sorted(out_preds.keys())
    n_pat = len(cids)
    raw_ece, cal_ece = [], []
    raw_brier, cal_brier = [], []
    raw_nll, cal_nll = [], []
    temps, biases = [], []

    raw_bc = np.zeros((n_pat, 10), dtype=np.int64)
    raw_bp = np.zeros((n_pat, 10), dtype=np.float64)
    raw_bq = np.zeros((n_pat, 10), dtype=np.float64)
    cal_bc = np.zeros((n_pat, 10), dtype=np.int64)
    cal_bp = np.zeros((n_pat, 10), dtype=np.float64)
    cal_bq = np.zeros((n_pat, 10), dtype=np.float64)

    organ_metrics = {oname: {"raw_ece": [], "cal_ece": [], "raw_brier": [], "cal_brier": [], "raw_nll": [], "cal_nll": []}
                     for oname in ORGAN_MAP.values()}

    for i, cid in enumerate(cids):
        d = out_preds[cid]
        temps.append(d["T"])
        biases.append(d["b"])

        r_res = binary_metrics_and_bins(d["raw_p"], d["y"], n_bins=10)
        c_res = binary_metrics_and_bins(d["cal_p"], d["y"], n_bins=10)

        raw_ece.append(r_res["ece"])
        cal_ece.append(c_res["ece"])
        raw_brier.append(r_res["brier"])
        cal_brier.append(c_res["brier"])
        raw_nll.append(r_res["nll"])
        cal_nll.append(c_res["nll"])

        raw_bc[i] = r_res["bin_counts"]
        raw_bp[i] = r_res["bin_sum_p"]
        raw_bq[i] = r_res["bin_sum_q"]
        cal_bc[i] = c_res["bin_counts"]
        cal_bp[i] = c_res["bin_sum_p"]
        cal_bq[i] = c_res["bin_sum_q"]

        for c_id, oname in ORGAN_MAP.items():
            om = (d["org"] == c_id)
            if om.sum() >= 20:
                ro = binary_metrics_and_bins(d["raw_p"][om], d["y"][om], n_bins=10)
                co = binary_metrics_and_bins(d["cal_p"][om], d["y"][om], n_bins=10)
                organ_metrics[oname]["raw_ece"].append(ro["ece"])
                organ_metrics[oname]["cal_ece"].append(co["ece"])
                organ_metrics[oname]["raw_brier"].append(ro["brier"])
                organ_metrics[oname]["cal_brier"].append(co["brier"])
                organ_metrics[oname]["raw_nll"].append(ro["nll"])
                organ_metrics[oname]["cal_nll"].append(co["nll"])

    def _wilcoxon_p(a, b):
        diff = np.asarray(a) - np.asarray(b)
        if np.all(np.abs(diff) < 1e-12):
            return 1.0
        return float(wilcoxon(a, b).pvalue)

    organ_summary = {}
    for oname, od in organ_metrics.items():
        organ_summary[oname] = {
            "raw_ece": patient_cluster_bootstrap_scalar(od["raw_ece"], n_boot=n_boot),
            "cal_ece": patient_cluster_bootstrap_scalar(od["cal_ece"], n_boot=n_boot),
            "raw_brier": patient_cluster_bootstrap_scalar(od["raw_brier"], n_boot=n_boot),
            "cal_brier": patient_cluster_bootstrap_scalar(od["cal_brier"], n_boot=n_boot),
            "raw_nll": patient_cluster_bootstrap_scalar(od["raw_nll"], n_boot=n_boot),
            "cal_nll": patient_cluster_bootstrap_scalar(od["cal_nll"], n_boot=n_boot),
            "wilcoxon_p_ece": _wilcoxon_p(od["raw_ece"], od["cal_ece"]),
            "wilcoxon_p_brier": _wilcoxon_p(od["raw_brier"], od["cal_brier"]),
            "wilcoxon_p_nll": _wilcoxon_p(od["raw_nll"], od["cal_nll"]),
        }

    return {
        "n_patients": n_pat,
        "temperature_mean_sd": [float(np.mean(temps)), float(np.std(temps, ddof=1)) if n_pat > 1 else 0.0],
        "bias_mean_sd": [float(np.mean(biases)), float(np.std(biases, ddof=1)) if n_pat > 1 else 0.0],
        "raw_ece": patient_cluster_bootstrap_scalar(raw_ece, n_boot=n_boot),
        "cal_ece": patient_cluster_bootstrap_scalar(cal_ece, n_boot=n_boot),
        "raw_brier": patient_cluster_bootstrap_scalar(raw_brier, n_boot=n_boot),
        "cal_brier": patient_cluster_bootstrap_scalar(cal_brier, n_boot=n_boot),
        "raw_nll": patient_cluster_bootstrap_scalar(raw_nll, n_boot=n_boot),
        "cal_nll": patient_cluster_bootstrap_scalar(cal_nll, n_boot=n_boot),
        "wilcoxon_p_ece": _wilcoxon_p(raw_ece, cal_ece),
        "wilcoxon_p_brier": _wilcoxon_p(raw_brier, cal_brier),
        "wilcoxon_p_nll": _wilcoxon_p(raw_nll, cal_nll),
        "reliability_raw": patient_cluster_bootstrap_reliability(raw_bc, raw_bp, raw_bq, n_boot=n_boot),
        "reliability_cal": patient_cluster_bootstrap_reliability(cal_bc, cal_bp, cal_bq, n_boot=n_boot),
        "per_organ": organ_summary,
    }


def summarize_triage_90patients(ua_preds: dict, ud_preds: dict, n_boot: int = 2000):
    """Patient-level 4-quadrant triage double-dissociation stats across all 90 nested cross-fitted patients."""
    cids = sorted(set(ua_preds.keys()) & set(ud_preds.keys()))
    # Compute global out-of-fold medians per outer fold (or patient-level within each outer fold)
    by_fold = {}
    for cid in cids:
        by_fold.setdefault(ua_preds[cid]["fold"], []).append(cid)

    pat_stats = {k: [] for k in [
        "spearman_abs", "q1_pct", "q2_pct", "q3_pct", "q4_pct",
        "q1_amb", "q2_amb", "q3_amb", "q4_amb",
        "q1_shift", "q2_shift", "q3_shift", "q4_shift",
    ]}

    for fk, fcids in sorted(by_fold.items()):
        # Out-of-fold thresholds tau_a, tau_d computed per fold on calibrated probabilities
        tau_a = float(np.median(np.concatenate([ua_preds[c]["cal_p"] for c in fcids])))
        tau_d = float(np.median(np.concatenate([ud_preds[c]["cal_p"] for c in fcids])))
        for cid in fcids:
            ca = ua_preds[cid]["cal_p"]
            cd = ud_preds[cid]["cal_p"]
            amb = ua_preds[cid]["y"]
            sh = ud_preds[cid]["y"]

            rho = float(spearmanr(ca, cd).statistic)
            pat_stats["spearman_abs"].append(abs(rho) if not np.isnan(rho) else 0.0)

            q1 = (ca < tau_a) & (cd < tau_d)
            q2 = (ca >= tau_a) & (cd < tau_d)
            q3 = (ca < tau_a) & (cd >= tau_d)
            q4 = (ca >= tau_a) & (cd >= tau_d)

            for qname, mask in [("q1", q1), ("q2", q2), ("q3", q3), ("q4", q4)]:
                pat_stats[f"{qname}_pct"].append(float(mask.mean() * 100.0))
                pat_stats[f"{qname}_amb"].append(float(amb[mask].mean() * 100.0) if mask.sum() > 0 else np.nan)
                pat_stats[f"{qname}_shift"].append(float(sh[mask].mean() * 100.0) if mask.sum() > 0 else np.nan)

    return {k: patient_cluster_bootstrap_scalar(v, n_boot=n_boot) for k, v in pat_stats.items()}


def analyze_all_folds(cache_dir: str, out_json: str, n_boot: int = 2000):
    """Loads all 5 fold caches and computes the complete nested calibration & reliability report."""
    patients_by_fold = {}
    seg_meta_all = {}

    for fold in range(5):
        cpath = os.path.join(cache_dir, f"fold_{fold}_patient_cal_cache.npz")
        npz = np.load(cpath, allow_pickle=True)
        cids = [str(x) for x in npz["case_ids"].tolist()]
        seg_meta = json.loads(str(npz["seg_meta_json"].item()))
        seg_meta_all.update(seg_meta)

        patients_by_fold[fold] = {}
        for cid in cids:
            patients_by_fold[fold][cid] = {
                "ua_logits": npz[f"{cid}__ua_logits"].astype(np.float32),
                "ud_logits": npz[f"{cid}__ud_logits"].astype(np.float32),
                "amb": npz[f"{cid}__amb"].astype(np.int32),
                "shift": npz[f"{cid}__shift"].astype(np.int32),
                "org": npz[f"{cid}__org"].astype(np.uint8),
                "seg_logits": npz[f"{cid}__seg_logits"].astype(np.float32),
                "seg_soft": npz[f"{cid}__seg_soft"].astype(np.float32),
                "seg_org": npz[f"{cid}__seg_org"].astype(np.uint8),
            }

    all_cids = sorted(seg_meta_all.keys())
    print(f"Loaded {len(all_cids)} unique patients across 5 folds. Running Nested Cross-Fitting + Cluster Bootstrap (B={n_boot})...", flush=True)

    # 1. Whole-volume & Per-Organ Multi-Rater Segmentation Calibration (exact full volume, N=90)
    wv_ece = [seg_meta_all[c]["whole_volume"]["ece"] for c in all_cids]
    wv_mr_ece = [seg_meta_all[c]["whole_volume"]["mr_ece_15bin"] for c in all_cids]
    wv_brier = [seg_meta_all[c]["whole_volume"]["brier"] for c in all_cids]
    wv_nll = [seg_meta_all[c]["whole_volume"]["nll"] for c in all_cids]

    seg_per_organ = {}
    for oname in ["pancreas", "kidney", "liver"]:
        eces = [seg_meta_all[c]["per_organ"][oname]["ece"] for c in all_cids]
        briers = [seg_meta_all[c]["per_organ"][oname]["brier"] for c in all_cids]
        briers_soft = [seg_meta_all[c]["per_organ"][oname]["brier_soft"] for c in all_cids]
        nlls = [seg_meta_all[c]["per_organ"][oname]["nll"] for c in all_cids]
        bc = np.array([seg_meta_all[c]["per_organ"][oname]["bin_counts"] for c in all_cids], dtype=np.int64)
        bp = np.array([seg_meta_all[c]["per_organ"][oname]["bin_sum_p"] for c in all_cids], dtype=np.float64)
        bq = np.array([seg_meta_all[c]["per_organ"][oname]["bin_sum_q"] for c in all_cids], dtype=np.float64)
        seg_per_organ[oname] = {
            "ece": patient_cluster_bootstrap_scalar(eces, n_boot=n_boot),
            "brier": patient_cluster_bootstrap_scalar(briers, n_boot=n_boot),
            "brier_soft": patient_cluster_bootstrap_scalar(briers_soft, n_boot=n_boot),
            "nll": patient_cluster_bootstrap_scalar(nlls, n_boot=n_boot),
            "reliability": patient_cluster_bootstrap_reliability(bc, bp, bq, n_boot=n_boot),
        }

    # Nested 3-fold temperature scaling check on segmentation logits (per-organ support ROI)
    seg_ts_temps = []
    seg_ts_organ_raw = {o: {"ece": [], "brier": [], "nll": []} for o in ["pancreas", "kidney", "liver"]}
    seg_ts_organ_cal = {o: {"ece": [], "brier": [], "nll": []} for o in ["pancreas", "kidney", "liver"]}
    for fk, pmap in sorted(patients_by_fold.items()):
        fcids = sorted(pmap.keys())
        inner_folds = [fcids[i::3] for i in range(3)]
        for j in range(3):
            eval_ids = inner_folds[j]
            fit_ids = [c for c in fcids if c not in eval_ids]
            t_opt = fit_multiclass_temperature(
                [pmap[c]["seg_logits"] for c in fit_ids],
                [pmap[c]["seg_soft"] for c in fit_ids],
            )
            seg_ts_temps.append(t_opt)
            for cid in eval_ids:
                lg = pmap[cid]["seg_logits"].astype(np.float64)
                sq = pmap[cid]["seg_soft"].astype(np.float64)
                so = pmap[cid]["seg_org"]
                # Raw softmax
                lg_r = lg - np.max(lg, axis=1, keepdims=True)
                p_raw = np.exp(lg_r) / np.sum(np.exp(lg_r), axis=1, keepdims=True)
                # Calibrated softmax
                lg_c = lg / t_opt
                lg_c = lg_c - np.max(lg_c, axis=1, keepdims=True)
                p_cal = np.exp(lg_c) / np.sum(np.exp(lg_c), axis=1, keepdims=True)
                for c_id, oname in ORGAN_MAP.items():
                    m = (so == c_id)
                    if m.sum() >= 20:
                        rr = binary_metrics_and_bins(p_raw[m, c_id], sq[m, c_id], n_bins=10)
                        cc = binary_metrics_and_bins(p_cal[m, c_id], sq[m, c_id], n_bins=10)
                        for k in ["ece", "brier", "nll"]:
                            seg_ts_organ_raw[oname][k].append(rr[k])
                            seg_ts_organ_cal[oname][k].append(cc[k])

    seg_ts_summary = {
        "temperature_mean_sd": [float(np.mean(seg_ts_temps)), float(np.std(seg_ts_temps, ddof=1))],
        "per_organ": {
            oname: {
                "raw_ece": patient_cluster_bootstrap_scalar(seg_ts_organ_raw[oname]["ece"], n_boot=n_boot),
                "cal_ece": patient_cluster_bootstrap_scalar(seg_ts_organ_cal[oname]["ece"], n_boot=n_boot),
                "raw_brier": patient_cluster_bootstrap_scalar(seg_ts_organ_raw[oname]["brier"], n_boot=n_boot),
                "cal_brier": patient_cluster_bootstrap_scalar(seg_ts_organ_cal[oname]["brier"], n_boot=n_boot),
                "raw_nll": patient_cluster_bootstrap_scalar(seg_ts_organ_raw[oname]["nll"], n_boot=n_boot),
                "cal_nll": patient_cluster_bootstrap_scalar(seg_ts_organ_cal[oname]["nll"], n_boot=n_boot),
            }
            for oname in ["pancreas", "kidney", "liver"]
        },
    }

    # 2. Uncertainty Heads (U_A and U_D) across all 4 Nested Cross-Fitting protocols
    protocols = ["split_9_9", "nested_3fold", "nested_lopo", "outer_5fold"]
    ua_results, ud_results = {}, {}
    nested3_ua_preds, nested3_ud_preds = None, None
    lopo_ua_preds, lopo_ud_preds = None, None

    for proto in protocols:
        print(f"  Evaluating protocol: {proto}...", flush=True)
        ua_p = run_calibration_protocol(patients_by_fold, proto, "ua")
        ud_p = run_calibration_protocol(patients_by_fold, proto, "ud")
        ua_results[proto] = summarize_head_protocol(ua_p, n_boot=n_boot)
        ud_results[proto] = summarize_head_protocol(ud_p, n_boot=n_boot)
        if proto == "nested_3fold":
            nested3_ua_preds, nested3_ud_preds = ua_p, ud_p
        elif proto == "nested_lopo":
            lopo_ua_preds, lopo_ud_preds = ua_p, ud_p

    # 3. 90-Patient Triage Double Dissociation under Nested Cross-Fitting
    triage_nested3 = summarize_triage_90patients(nested3_ua_preds, nested3_ud_preds, n_boot=n_boot)
    triage_lopo = summarize_triage_90patients(lopo_ua_preds, lopo_ud_preds, n_boot=n_boot)

    report = {
        "n_unique_patients": len(all_cids),
        "n_bootstrap": n_boot,
        "segmentation_calibration": {
            "whole_volume_4class": {
                "ece_15bin": patient_cluster_bootstrap_scalar(wv_ece, n_boot=n_boot),
                "mr_ece_15bin": patient_cluster_bootstrap_scalar(wv_mr_ece, n_boot=n_boot),
                "brier": patient_cluster_bootstrap_scalar(wv_brier, n_boot=n_boot),
                "nll": patient_cluster_bootstrap_scalar(wv_nll, n_boot=n_boot),
            },
            "per_organ_local_support": seg_per_organ,
            "nested_3fold_temperature_scaling_check": seg_ts_summary,
        },
        "uncertainty_calibration": {
            "U_A": ua_results,
            "U_D": ud_results,
        },
        "triage_90patients_nested_3fold": triage_nested3,
        "triage_90patients_nested_lopo": triage_lopo,
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved comprehensive calibration audit report to: {out_json}", flush=True)

    # Print concise verification summary
    print("\n=== PER-ORGAN SEGMENTATION CALIBRATION (N=90, Exact Full Volume, Patient Cluster Bootstrap 95% CI) ===")
    for oname in ["pancreas", "kidney", "liver"]:
        s = seg_per_organ[oname]
        print(
            f"  {oname:8s}: ECE={s['ece']['mean']:.4f} [{s['ece']['ci95'][0]:.4f}, {s['ece']['ci95'][1]:.4f}] | "
            f"Brier={s['brier']['mean']:.4f} [{s['brier']['ci95'][0]:.4f}, {s['brier']['ci95'][1]:.4f}] | "
            f"NLL={s['nll']['mean']:.4f} [{s['nll']['ci95'][0]:.4f}, {s['nll']['ci95'][1]:.4f}]"
        )
    print("\n=== U_A & U_D CALIBRATION ACROSS PROTOCOLS (Patient-Level Mean [95% Cluster Bootstrap CI]) ===")
    for head_name, res_dict in [("U_A", ua_results), ("U_D", ud_results)]:
        for proto in protocols:
            r = res_dict[proto]
            print(
                f"  {head_name} [{proto:12s}, N={r['n_patients']:2d}]: "
                f"ECE {r['raw_ece']['mean']:.4f}->{r['cal_ece']['mean']:.4f} [{r['cal_ece']['ci95'][0]:.4f},{r['cal_ece']['ci95'][1]:.4f}] | "
                f"Brier {r['raw_brier']['mean']:.4f}->{r['cal_brier']['mean']:.4f} [{r['cal_brier']['ci95'][0]:.4f},{r['cal_brier']['ci95'][1]:.4f}] | "
                f"NLL {r['raw_nll']['mean']:.4f}->{r['cal_nll']['mean']:.4f} [{r['cal_nll']['ci95'][0]:.4f},{r['cal_nll']['ci95'][1]:.4f}]"
            )


def main():
    parser = argparse.ArgumentParser(description="Patient-Level Nested Cross-Fitting Calibration Audit (90 patients)")
    parser.add_argument("--ckpt_root", default="checkpoints/curvas90_dualseg_v3")
    parser.add_argument("--ckpt_name", default="best_model.pth")
    parser.add_argument("--cfg_root", default="configs/curvas90_dualseg_v3")
    parser.add_argument("--cache_dir", default="results/curvas90_nested_calibration/cache")
    parser.add_argument("--out_json", default="results/curvas90_nested_calibration/nested_calibration_90patients.json")
    parser.add_argument("--sw_batch_size", type=int, default=2)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--analyze_only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | ckpt_name={args.ckpt_name} | sw_batch_size={args.sw_batch_size} | n_boot={args.n_boot}", flush=True)

    if not args.analyze_only:
        for fold in range(5):
            ckpt_path = os.path.join(args.ckpt_root, f"fold_{fold}", args.ckpt_name)
            cfg_path = os.path.join(args.cfg_root, f"fold_{fold}.yaml")
            cache_path = os.path.join(args.cache_dir, f"fold_{fold}_patient_cal_cache.npz")
            collect_fold_cache(fold, ckpt_path, cfg_path, cache_path, device, sw_batch_size=args.sw_batch_size)

    analyze_all_folds(args.cache_dir, args.out_json, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
