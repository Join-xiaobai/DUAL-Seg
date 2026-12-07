"""
Apples-to-Apples Full-Volume Evaluation (Official CURVAS + Gate 4 Disentanglement)
for External Uncertainty Baselines:
- `mc_dropout`: T stochastic MC Dropout passes (Expected Entropy -> U_A, BALD MI -> U_D)
- `evidential`: Dirichlet Evidential 3D U-Net (Expected Entropy -> U_A, Vacuity K/S -> U_D)
- `deep_ensemble`: M seeded 3D U-Net checkpoints (Expected Entropy -> U_A, JSD/MI -> U_D)

Uses the EXACT same full-volume sliding-window inference, official CURVAS CRPS/LCC metrics,
5 unseen shift families, random seeds, case-split Platt calibration, and 4-way triage matrix as
`src/evaluate_fullvol.py` and `src/calibration/gate4_evaluation.py --fullvol`.
"""

import os
import json
import time
import yaml
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.stats import spearmanr

from src.datasets.curvas_dataset import CURVASFullVolumeDataset
from src.models.baselines import MCDropoutUNet3D, EvidentialUNet3D, aggregate_deep_ensemble
from src.utils.sliding_window import _build_gaussian_weight, _compute_steps
from src.calibration.gate4_evaluation import (
    PlattTemperatureScaler,
    apply_unseen_eval_shift,
    compute_binary_ece,
)
from src.metrics.evaluation import (
    apply_lcc_postprocessing,
    compute_dice_score,
    compute_multi_rater_dice,
    compute_curvas_consensus_dice,
    compute_curvas_volume_crps,
    compute_multirater_ece,
    compute_surface_metrics,
    compute_ged,
    compute_ece,
    compute_brier_score,
)


def _safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p_c = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def _load_baseline_models(method: str, ckpts, device: torch.device):
    models = []
    for p in ckpts:
        ckpt = torch.load(p, map_location=device, weights_only=False)
        mcfg = ckpt.get("config", {}).get("model", {})
        base_ch = int(mcfg.get("base_channels", 24))
        mults = tuple(mcfg.get("channel_mults", [1, 2, 4, 8]))
        if method == "mc_dropout":
            dp = float(ckpt.get("dropout_p", 0.15))
            m = MCDropoutUNet3D(base_channels=base_ch, channel_mults=mults, dropout_p=dp).to(device)
        elif method == "evidential":
            m = EvidentialUNet3D(base_channels=base_ch, channel_mults=mults).to(device)
        else:
            m = MCDropoutUNet3D(base_channels=base_ch, channel_mults=mults, dropout_p=0.0).to(device)
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def sliding_window_baseline_uncertainty(
    models,
    method: str,
    volume: torch.Tensor,
    patch_size=(64, 128, 128),
    overlap=0.5,
    sw_batch_size=4,
    mc_samples=8,
    device=torch.device("cuda"),
    use_amp=True,
):
    """3D Gaussian sliding-window full-volume inference producing seg_probs, u_a_map, u_d_map, u_d_case."""
    vol = volume.unsqueeze(0) if volume.ndim == 4 else volume
    _, _, D, H, W = vol.shape
    pd, ph, pw = patch_size
    pad_d, pad_h, pad_w = max(0, pd - D), max(0, ph - H), max(0, pw - W)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        vol = F.pad(vol, (0, pad_w, 0, pad_h, 0, pad_d), mode="constant", value=0.0)
    _, _, pD, pH, pW = vol.shape

    coords = [
        (z, y, x)
        for z in _compute_steps(pD, pd, overlap)
        for y in _compute_steps(pH, ph, overlap)
        for x in _compute_steps(pW, pw, overlap)
    ]
    num_classes = getattr(models[0], "num_classes", 4)
    prob_acc = torch.zeros((num_classes, pD, pH, pW), dtype=torch.float32)
    ua_acc = torch.zeros((pD, pH, pW), dtype=torch.float32)
    ud_acc = torch.zeros((pD, pH, pW), dtype=torch.float32)
    w_acc = torch.zeros((pD, pH, pW), dtype=torch.float32)
    gw = _build_gaussian_weight(patch_size)
    case_scores = []

    for start in range(0, len(coords), sw_batch_size):
        bcoords = coords[start : start + sw_batch_size]
        patches = torch.cat(
            [vol[:, :, z : z + pd, y : y + ph, x : x + pw] for (z, y, x) in bcoords], dim=0
        ).to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=(use_amp and device.type == "cuda")):
            if method == "mc_dropout":
                out = models[0].predict_mc(patches, num_samples=mc_samples)
            elif method == "evidential":
                out = models[0](patches)
            else:
                out = aggregate_deep_ensemble(models, patches)

        pb = out["seg_probs"].float().cpu()
        ua = out["u_a_map"].float().cpu()[:, 0]
        ud = out["u_d_map"].float().cpu()[:, 0]
        case_scores.extend(out["u_d_case"].float().cpu().reshape(-1).tolist())

        for i, (z, y, x) in enumerate(bcoords):
            prob_acc[:, z : z + pd, y : y + ph, x : x + pw] += pb[i] * gw
            ua_acc[z : z + pd, y : y + ph, x : x + pw] += ua[i] * gw
            ud_acc[z : z + pd, y : y + ph, x : x + pw] += ud[i] * gw
            w_acc[z : z + pd, y : y + ph, x : x + pw] += gw

    ws = w_acc.clamp(min=1e-6)
    seg_probs = (prob_acc / ws.unsqueeze(0))[:, :D, :H, :W].numpy()
    ua_map = (ua_acc / ws)[:D, :H, :W].numpy()
    ud_map = (ud_acc / ws)[:D, :H, :W].numpy()

    arr = np.sort(np.asarray(case_scores, dtype=np.float64))
    top_k = max(1, int(np.ceil(0.25 * len(arr))))
    ud_case = float(arr[-top_k:].mean())
    return {
        "seg_probs": seg_probs,
        "u_a_map": ua_map,
        "u_d_map": ud_map,
        "u_d_case": ud_case,
    }


def evaluate_baseline(method: str, ckpts, config_path: str, out_json: str, mc_samples: int = 8, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    val_cases = data_cfg["val_cases"]
    patch_size = tuple(data_cfg.get("patch_size", [64, 128, 128]))
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")
    sw_overlap = float(data_cfg.get("sw_overlap", 0.5))
    sw_batch_size = int(data_cfg.get("sw_batch_size", 4))

    models = _load_baseline_models(method, ckpts, device)
    fv_ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=val_cases, cache_in_ram=False)

    unseen_shifts = [
        "rician_noise",
        "sinusoidal_bias",
        "anisotropic_z_blur",
        "severe_contrast_noise",
        "localized_artifact",
    ]

    seg_records = []
    case_ids_vox = []
    u_a_list, u_d_list, single_ent_list = [], [], []
    true_amb_list, true_shift_list, shift_fail_list = [], [], []
    case_ud_scores, case_ent_scores, case_is_shifted = [], [], []
    per_shift_auc = {}
    rng = np.random.RandomState(42)

    print(
        f"Evaluating Baseline [{method}] on {len(fv_ds)} full volumes "
        f"(patch={patch_size}, mc_samples={mc_samples if method=='mc_dropout' else 1})...",
        flush=True,
    )
    t_all = time.time()

    for c_idx in range(len(fv_ds)):
        t0 = time.time()
        item = fv_ds[c_idx]
        case_id = item["case_id"]
        vol_cpu = item["image"].unsqueeze(0)
        consensus = item["consensus"].numpy()
        soft_label = item["soft_label"].numpy()
        rater_entropy = item["rater_entropy"].numpy()
        spacing_zyx = tuple(float(s) for s in item["spacing_zyx"].tolist())

        out_c = sliding_window_baseline_uncertainty(
            models, method, vol_cpu, patch_size=patch_size, overlap=sw_overlap,
            sw_batch_size=sw_batch_size, mc_samples=mc_samples, device=device, use_amp=(device.type == "cuda"),
        )
        probs_c = out_c["seg_probs"]
        pred_raw = np.argmax(probs_c, axis=0)
        pred_lcc = apply_lcc_postprocessing(pred_raw)
        ua_c = out_c["u_a_map"]
        ud_c = out_c["u_d_map"]
        ud_case_c = out_c["u_d_case"]
        ent_c = -np.sum(probs_c * np.log(probs_c + 1e-7), axis=0) / np.log(4.0)

        # Official CURVAS + LCC Segmentation Metrics on clean volume
        rec = {
            "case_id": case_id,
            "dice_raw_mean": compute_dice_score(pred_raw, consensus)["dice_mean"],
            **compute_dice_score(pred_lcc, consensus),
            **compute_surface_metrics(pred_lcc, consensus, spacing_zyx=spacing_zyx),
            "ece": compute_ece(probs_c, consensus),
            "brier": compute_brier_score(probs_c, soft_label),
        }
        if "raters" in item:
            raters = item["raters"].numpy()
            rec.update(compute_multi_rater_dice(pred_lcc, raters))
            rec.update(compute_curvas_consensus_dice(pred_lcc, probs_c, raters))
            rec.update(compute_curvas_volume_crps(probs_c, pred_lcc, raters, spacing_zyx=spacing_zyx))
            rec["curvas_mr_ece"] = compute_multirater_ece(probs_c, raters, num_bins=50)
            rec["ged_sq"] = compute_ged(pred_lcc, raters)
        seg_records.append(rec)

        # Exact same Gate 4 sampling & 5 unseen shifts
        sample_mask = (consensus > 0) | (rater_entropy > 0.05) | (rng.rand(*consensus.shape) < 0.005)
        amb_bin = (rater_entropy > 0.15).astype(np.int32)
        n_sel = int(sample_mask.sum())

        for s_idx, shift_name in enumerate(unseen_shifts):
            case_ud_scores.append(ud_case_c)
            case_ent_scores.append(float(ent_c[sample_mask].mean()))
            case_is_shifted.append(0)

            case_ids_vox.extend([case_id] * n_sel)
            u_a_list.append(ua_c[sample_mask].ravel())
            u_d_list.append(ud_c[sample_mask].ravel())
            single_ent_list.append(ent_c[sample_mask].ravel())
            true_amb_list.append(amb_bin[sample_mask].ravel())
            true_shift_list.append(np.zeros(n_sel, dtype=np.int32))
            shift_fail_list.append(np.zeros(n_sel, dtype=np.int32))

            shifted_vol, shift_gt_mask = apply_unseen_eval_shift(
                vol_cpu, shift_name, seed=5000 + c_idx * 10 + s_idx
            )
            out_s = sliding_window_baseline_uncertainty(
                models, method, shifted_vol, patch_size=patch_size, overlap=sw_overlap,
                sw_batch_size=sw_batch_size, mc_samples=mc_samples, device=device, use_amp=(device.type == "cuda"),
            )
            probs_s = out_s["seg_probs"]
            pred_s = np.argmax(probs_s, axis=0)
            ua_s = out_s["u_a_map"]
            ud_s = out_s["u_d_map"]
            ud_case_s = out_s["u_d_case"]
            ent_s = -np.sum(probs_s * np.log(probs_s + 1e-7), axis=0) / np.log(4.0)

            case_ud_scores.append(ud_case_s)
            case_ent_scores.append(float(ent_s[sample_mask].mean()))
            case_is_shifted.append(1)

            sfail = ((pred_raw == consensus) & (pred_s != consensus)).astype(np.int32)
            case_ids_vox.extend([case_id] * n_sel)
            u_a_list.append(ua_s[sample_mask].ravel())
            u_d_list.append(ud_s[sample_mask].ravel())
            single_ent_list.append(ent_s[sample_mask].ravel())
            true_amb_list.append(amb_bin[sample_mask].ravel())
            true_shift_list.append(shift_gt_mask[sample_mask].ravel())
            shift_fail_list.append(sfail[sample_mask].ravel())

            if shift_name not in per_shift_auc:
                per_shift_auc[shift_name] = {"ud": [], "ent": [], "y": []}
            per_shift_auc[shift_name]["ud"].append(np.concatenate([ud_c[sample_mask], ud_s[sample_mask]]))
            per_shift_auc[shift_name]["ent"].append(np.concatenate([ent_c[sample_mask], ent_s[sample_mask]]))
            per_shift_auc[shift_name]["y"].append(
                np.concatenate([np.zeros(n_sel, dtype=np.int32), shift_gt_mask[sample_mask]])
            )

        print(
            f"  [{c_idx+1}/{len(fv_ds)}] {case_id} ({time.time()-t0:.1f}s) | "
            f"Dice:{rec['dice_mean']:.4f} | CDice:{rec.get('curvas_cons_dice_mean',-1):.4f} | "
            f"HD95:{rec['hd95_mean'] if rec['hd95_mean'] is not None else -1:.1f}mm | "
            f"CRPS:{rec.get('crps_ml_mean',-1):.1f}mL",
            flush=True,
        )

    u_a_arr = np.concatenate(u_a_list)
    u_d_arr = np.concatenate(u_d_list)
    ent_arr = np.concatenate(single_ent_list)
    amb_arr = np.concatenate(true_amb_list)
    sh_arr = np.concatenate(true_shift_list)
    sf_arr = np.concatenate(shift_fail_list)
    cid_arr = np.array(case_ids_vox)

    max_n = 150000
    if len(u_a_arr) > max_n:
        idx = rng.choice(len(u_a_arr), size=max_n, replace=False)
        u_a_arr, u_d_arr, ent_arr = u_a_arr[idx], u_d_arr[idx], ent_arr[idx]
        amb_arr, sh_arr, sf_arr, cid_arr = amb_arr[idx], sh_arr[idx], sf_arr[idx], cid_arr[idx]

    # Disentanglement metrics
    auc_ua_amb = float(roc_auc_score(amb_arr, u_a_arr))
    auc_ud_amb = float(roc_auc_score(amb_arr, u_d_arr))
    ap_ua_amb = float(average_precision_score(amb_arr, u_a_arr))

    auc_ud_shift = float(roc_auc_score(sh_arr, u_d_arr))
    auc_ua_shift = float(roc_auc_score(sh_arr, u_a_arr))
    ap_ud_shift = float(average_precision_score(sh_arr, u_d_arr))
    auc_case_ud = float(roc_auc_score(case_is_shifted, case_ud_scores))
    auc_ud_fail = float(roc_auc_score(sf_arr, u_d_arr)) if sf_arr.sum() > 0 else 0.0
    auc_comb_fail = float(roc_auc_score(sf_arr, 0.5 * (u_a_arr + u_d_arr))) if sf_arr.sum() > 0 else 0.0

    per_shift_summary = {
        sname: {
            "U_D_roc_auc": float(roc_auc_score(np.concatenate(d["y"]), np.concatenate(d["ud"]))),
            "single_entropy_roc_auc": float(roc_auc_score(np.concatenate(d["y"]), np.concatenate(d["ent"]))),
        }
        for sname, d in per_shift_auc.items()
    }

    # Case-split Platt calibration
    unique_cases = sorted(set(cid_arr.tolist()))
    fit_cases = set(unique_cases[: max(1, len(unique_cases) // 2)])
    fit_mask = np.isin(cid_arr, list(fit_cases))
    test_mask = ~fit_mask if (~fit_mask).sum() > 0 else fit_mask

    ua_logits = _safe_logit(u_a_arr)
    ud_logits = _safe_logit(u_d_arr)
    cal_ua = PlattTemperatureScaler().fit(ua_logits[fit_mask], amb_arr[fit_mask])
    calib_ua = cal_ua.predict(ua_logits[test_mask])
    cal_ud = PlattTemperatureScaler().fit(ud_logits[fit_mask], sh_arr[fit_mask])
    calib_ud = cal_ud.predict(ud_logits[test_mask])

    calib_ua_ece = compute_binary_ece(calib_ua, amb_arr[test_mask])
    calib_ud_ece = compute_binary_ece(calib_ud, sh_arr[test_mask])
    spearman_corr = float(spearmanr(calib_ua, calib_ud).statistic)

    def _mean_valid(k):
        vals = [r[k] for r in seg_records if r.get(k) is not None]
        return float(np.mean(vals)) if vals else None

    seg_keys = [
        "dice_raw_mean", "dice_mean", "dice_pancreas", "dice_kidney", "dice_liver",
        "mr_dice_mean", "curvas_cons_dice_mean", "hd95_mean", "nsd_mean",
        "crps_ml_mean", "vol_err_pct_mean", "ged_sq", "ece", "curvas_mr_ece", "brier",
    ]
    report = {
        "method": method,
        "ckpts": ckpts,
        "mc_samples": mc_samples if method == "mc_dropout" else 1,
        "total_elapsed_s": round(time.time() - t_all, 2),
        "segmentation_fullvol_lcc": {k: _mean_valid(k) for k in seg_keys if _mean_valid(k) is not None},
        "failure_mode_aleatoric_ambiguity": {
            "U_A_roc_auc": auc_ua_amb,
            "U_A_pr_auc": ap_ua_amb,
            "U_D_cross_roc_auc": auc_ud_amb,
        },
        "failure_mode_epistemic_domain_shift": {
            "U_D_voxel_roc_auc": auc_ud_shift,
            "U_D_voxel_pr_auc": ap_ud_shift,
            "U_A_cross_voxel_roc_auc": auc_ua_shift,
            "U_D_case_roc_auc": auc_case_ud,
            "shift_collapse_U_D_roc_auc": auc_ud_fail,
            "shift_collapse_combined_roc_auc": auc_comb_fail,
            "per_unseen_shift_voxel_auc": per_shift_summary,
        },
        "separate_calibration": {
            "U_A_calibrated_ece": calib_ua_ece,
            "U_A_calibrated_brier": float(brier_score_loss(amb_arr[test_mask], calib_ua)),
            "U_D_calibrated_ece": calib_ud_ece,
            "U_D_calibrated_brier": float(brier_score_loss(sh_arr[test_mask], calib_ud)),
            "spearman_corr_ua_ud": spearman_corr,
        },
        "per_case_seg": seg_records,
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 72)
    print(f"  BASELINE [{method.upper()}] FULL-VOLUME SUMMARY")
    print("=" * 72)
    sg = report["segmentation_fullvol_lcc"]
    print(
        f"  Seg (LCC): Dice={sg['dice_mean']:.4f} | CURVAS-CDice={sg.get('curvas_cons_dice_mean',0):.4f} | "
        f"HD95={sg.get('hd95_mean',-1):.2f}mm | NSD={sg.get('nsd_mean',0):.4f} | "
        f"CRPS={sg.get('crps_ml_mean',-1):.1f}mL | GED={sg.get('ged_sq',-1):.4f}"
    )
    print(f"  Failure Mode A (Amb):   U_A AUC={auc_ua_amb:.4f} (PR={ap_ua_amb:.4f}) | U_D cross={auc_ud_amb:.4f}")
    print(f"  Failure Mode D (Shift): U_D AUC={auc_ud_shift:.4f} (PR={ap_ud_shift:.4f}) | U_A cross={auc_ua_shift:.4f} | Case={auc_case_ud:.4f}")
    print(f"  Calibrated ECE:         U_A={calib_ua_ece:.4f} | U_D={calib_ud_ece:.4f} | Spearman={spearman_corr:+.3f}")
    print("=" * 72 + "\n", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apples-to-apples full-volume evaluation for external baselines")
    parser.add_argument("--method", required=True, choices=["mc_dropout", "evidential", "deep_ensemble"])
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--mc_samples", type=int, default=8)
    args = parser.parse_args()
    evaluate_baseline(args.method, args.ckpts, args.config, args.out_json, mc_samples=args.mc_samples)
