"""
Gate 4 — Method Gate Evaluation & Disentanglement Calibration Benchmark (v2):
Rigorous verification that U_A and U_D are genuinely disentangled, separately calibrated,
and each predicts its intended failure mode significantly better than:
  (a) a single conflated uncertainty baseline (Softmax Entropy), and
  (b) the opposite uncertainty head (cross-specificity test).

Evaluates on deterministic validation patches under Clean + UNSEEN Domain Shifts
(Rician noise, sinusoidal bias field, anisotropic Z-blur, contrast drift, localized artifact):
1. Failure Mode A (Inter-expert Annotation Ambiguity, across Clean + Shifted views):
   - ROC-AUC / PR-AUC of U_A vs Single Softmax Entropy vs U_D (cross-check)
2. Failure Mode D (Domain Shift & Shift-Induced Segmentation Collapse):
   - D1 Voxel-level & Case-level Domain Shift Detection (Clean vs Unseen Shifted):
     ROC-AUC / PR-AUC of U_D (and U_D_case) vs Single Softmax Entropy vs U_A (cross-check)
   - D2 Shift-Induced Segmentation Failure (clean-correct -> shift-wrong voxels):
     ROC-AUC / PR-AUC of U_D vs Single Softmax Entropy
3. Separate Calibration (Platt/Temperature scaling fit on held-out half of validation):
   - Pre- vs Post-calibration Binary ECE and Brier score for U_A and U_D separately
4. 4-Way Clinical Triage Matrix & Statistical Disentanglement:
   - Quadrant proportions (Q1–Q4), per-quadrant disagreement & shift rates,
     and |Spearman(U_A, U_D)|.
"""

import os
import json
import yaml
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.optimize import minimize
from scipy.stats import spearmanr

from src.models.dual_seg import DUALSeg
from src.datasets.curvas_dataset import CURVASDataset, CURVASFullVolumeDataset
from src.utils.sliding_window import sliding_window_inference_3d


class PlattTemperatureScaler:
    """2-parameter logistic calibration (logits / T + b) fitted via NLL minimization."""
    def __init__(self):
        self.temperature = 1.0
        self.bias = 0.0

    def fit(self, logits: np.ndarray, targets: np.ndarray):
        logits = np.clip(logits.astype(np.float64), -30.0, 30.0)
        targets = targets.astype(np.float64)

        def nll_loss(params):
            t, b = params
            scaled = np.clip(logits / max(t, 1e-3) + b, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-scaled))
            probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
            return -np.mean(targets * np.log(probs) + (1.0 - targets) * np.log(1.0 - probs))

        res = minimize(nll_loss, [1.0, 0.0], bounds=[(0.05, 15.0), (-8.0, 8.0)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        self.bias = float(res.x[1])
        return self

    def predict(self, logits: np.ndarray) -> np.ndarray:
        scaled = np.clip(logits.astype(np.float64) / self.temperature + self.bias, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float64)


def compute_binary_ece(preds: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(preds), 1)
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        if i == n_bins - 1:
            m = (preds >= low) & (preds <= high)
        else:
            m = (preds >= low) & (preds < high)
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(targets[m].mean()) - float(preds[m].mean()))
    return float(ece)


def apply_unseen_eval_shift(images: torch.Tensor, shift_type: str, seed: int):
    """
    Applies held-out / unseen domain shifts for Gate 4 evaluation.
    Returns (shifted_images, shift_gt_mask_np) where shift_gt_mask_np is binary (D, H, W).
    """
    device = images.device
    B, C, D, H, W = images.shape
    gen = torch.Generator(device=device).manual_seed(seed)

    if shift_type == "rician_noise":
        n1 = torch.randn(images.shape, generator=gen, device=device, dtype=images.dtype) * 0.11
        n2 = torch.randn(images.shape, generator=gen, device=device, dtype=images.dtype) * 0.11
        shifted = torch.clamp(torch.sqrt((images + n1) ** 2 + n2 ** 2 + 1e-8), 0.0, 1.0)
        mask = np.ones((D, H, W), dtype=np.int32)
    elif shift_type == "sinusoidal_bias":
        zz = torch.linspace(0, np.pi, D, device=device).view(1, 1, D, 1, 1)
        yy = torch.linspace(0, 1.5 * np.pi, H, device=device).view(1, 1, 1, H, 1)
        xx = torch.linspace(0, 1.5 * np.pi, W, device=device).view(1, 1, 1, 1, W)
        field = 1.0 + 0.35 * torch.sin(zz + yy) * torch.cos(xx)
        shifted = torch.clamp(images * field + 0.04, 0.0, 1.0)
        mask = np.ones((D, H, W), dtype=np.int32)
    elif shift_type == "anisotropic_z_blur":
        shifted = F.avg_pool3d(images, kernel_size=(5, 1, 1), stride=1, padding=(2, 0, 0))
        mask = np.ones((D, H, W), dtype=np.int32)
    elif shift_type == "severe_contrast_noise":
        n = torch.randn(images.shape, generator=gen, device=device, dtype=images.dtype) * 0.08
        shifted = torch.clamp(images * 1.30 - 0.06 + n, 0.0, 1.0)
        mask = np.ones((D, H, W), dtype=np.int32)
    elif shift_type == "localized_artifact":
        n = torch.randn(images.shape, generator=gen, device=device, dtype=images.dtype) * 0.14
        corrupted = torch.clamp(images * 1.25 + n, 0.0, 1.0)
        m = torch.zeros((1, 1, D, H, W), device=device, dtype=images.dtype)
        m[:, :, D // 4 : 3 * D // 4, H // 4 : 3 * H // 4, W // 4 : 3 * W // 4] = 1.0
        shifted = images * (1.0 - m) + corrupted * m
        mask = m[0, 0].cpu().numpy().astype(np.int32)
    else:
        raise ValueError(f"Unknown shift_type: {shift_type}")

    return shifted, mask


def _load_model_from_ckpt(ckpt_path: str, device: torch.device) -> DUALSeg:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt.get("config", {}).get("model", {})
    sd = ckpt["model_state_dict"]
    mode = mcfg.get("disentangle_mode", "legacy")
    app_channels = mcfg.get("app_channels", 10)
    use_energy_residual = "ud_energy_scale" in sd
    use_signed_app = bool(mcfg.get("use_signed_app", False))
    base_channels = int(mcfg.get("base_channels", 24))
    channel_mults = tuple(mcfg.get("channel_mults", [1, 2, 4, 8]))
    if "app_stats.running_mean" in sd:
        mode = "v2"
        app_channels = int(sd["app_stats.running_mean"].shape[1])
        if "ud_dense_head.0.weight" in sd and app_channels == 10:
            ud_in_actual = int(sd["ud_dense_head.0.weight"].shape[1])
            ch0 = base_channels * channel_mults[0]
            use_signed_app = (ud_in_actual == 2 * app_channels + 4 + ch0)
    use_bottleneck_attn = any(k.startswith("bn_attn.") for k in sd) or bool(mcfg.get("use_bottleneck_attn", False))
    use_deep_supervision = any(k.startswith("ds_head1.") for k in sd) or bool(mcfg.get("use_deep_supervision", False))
    model = DUALSeg(
        in_channels=mcfg.get("in_channels", 1),
        num_classes=mcfg.get("num_classes", 4),
        base_channels=base_channels,
        channel_mults=channel_mults,
        disentangle_mode=mode,
        detach_uncertainty_heads=mcfg.get("detach_uncertainty_heads", True),
        app_channels=app_channels,
        use_energy_residual=use_energy_residual,
        use_signed_app=use_signed_app,
        use_bottleneck_attn=use_bottleneck_attn,
        use_deep_supervision=use_deep_supervision,
    ).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def run_gate4_audit(dual_seg_ckpt: str, std_ckpt: str, config_path: str, out_json: str, device, fullvol: bool = False):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    val_cases = data_cfg.get("val_cases", ["UKCHLL049", "UKCHLL051", "UKCHLL058", "UKCHLL059", "UKCHLL061"])
    patch_size = tuple(data_cfg.get("patch_size", [32, 128, 128]))
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_rois")

    dual_model = _load_model_from_ckpt(dual_seg_ckpt, device)
    std_model = _load_model_from_ckpt(std_ckpt, device)

    unseen_shifts = [
        "rician_noise",
        "sinusoidal_bias",
        "anisotropic_z_blur",
        "severe_contrast_noise",
        "localized_artifact",
    ]

    # Voxel-level collectors (with case index for clean case-level calibration split)
    case_ids_vox = []
    u_a_list, u_a_logits_list = [], []
    u_d_list, u_d_logits_list = [], []
    single_ent_list = []
    true_amb_list = []
    true_shift_list = []
    shift_induced_fail_list = []

    # Case-level collectors
    case_ud_scores, case_single_ent_scores, case_is_shifted = [], [], []
    per_shift_auc = {}

    rng = np.random.RandomState(42)

    if fullvol:
        sw_overlap = float(data_cfg.get("sw_overlap", 0.5))
        sw_batch_size = int(data_cfg.get("sw_batch_size", 4))
        fv_ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=val_cases, cache_in_ram=False)
        print(
            f"Running FULL-VOLUME Gate 4 v2 Audit on {len(fv_ds)} validation cases "
            f"(patch={patch_size}, overlap={sw_overlap}, 5 unseen shifts/case)...",
            flush=True,
        )
        with torch.no_grad():
            for c_idx in range(len(fv_ds)):
                item = fv_ds[c_idx]
                case_id = item["case_id"]
                vol_cpu = item["image"].unsqueeze(0)  # (1, 1, D, H, W) on CPU
                consensus = item["consensus"].numpy()
                rater_entropy = item["rater_entropy"].numpy()

                out_c = sliding_window_inference_3d(
                    dual_model, vol_cpu, patch_size=patch_size, overlap=sw_overlap,
                    sw_batch_size=sw_batch_size, device=device, use_amp=(device.type == "cuda"),
                )
                probs_clean = out_c["seg_probs"].numpy()
                pred_clean = np.argmax(probs_clean, axis=0)
                ua_c = out_c["u_a_map"].numpy()
                ua_log_c = out_c["u_a_logits"].numpy()
                ud_c = out_c["u_d_map"].numpy()
                ud_log_c = out_c["u_d_logits"].numpy()
                ud_case_c = float(out_c["u_d_case"].item())

                if std_ckpt == dual_seg_ckpt:
                    probs_std_c = probs_clean
                else:
                    out_std_c = sliding_window_inference_3d(
                        std_model, vol_cpu, patch_size=patch_size, overlap=sw_overlap,
                        sw_batch_size=sw_batch_size, device=device, use_amp=(device.type == "cuda"),
                    )
                    probs_std_c = out_std_c["seg_probs"].numpy()
                ent_c = -np.sum(probs_std_c * np.log(probs_std_c + 1e-7), axis=0) / np.log(4.0)

                sample_mask = (consensus > 0) | (rater_entropy > 0.05) | (rng.rand(*consensus.shape) < 0.005)
                amb_bin = (rater_entropy > 0.15).astype(np.int32)
                n_sel = int(sample_mask.sum())

                # Record clean case (weight balanced 1 clean vs 1 shifted per shift family)
                for s_idx, shift_name in enumerate(unseen_shifts):
                    case_ud_scores.append(ud_case_c)
                    case_single_ent_scores.append(float(ent_c[sample_mask].mean()))
                    case_is_shifted.append(0)

                    case_ids_vox.extend([case_id] * n_sel)
                    u_a_list.append(ua_c[sample_mask].ravel())
                    u_a_logits_list.append(ua_log_c[sample_mask].ravel())
                    u_d_list.append(ud_c[sample_mask].ravel())
                    u_d_logits_list.append(ud_log_c[sample_mask].ravel())
                    single_ent_list.append(ent_c[sample_mask].ravel())
                    true_amb_list.append(amb_bin[sample_mask].ravel())
                    true_shift_list.append(np.zeros(n_sel, dtype=np.int32))
                    shift_induced_fail_list.append(np.zeros(n_sel, dtype=np.int32))

                    shifted_vol, shift_gt_mask = apply_unseen_eval_shift(
                        vol_cpu, shift_name, seed=5000 + c_idx * 10 + s_idx
                    )
                    out_s = sliding_window_inference_3d(
                        dual_model, shifted_vol, patch_size=patch_size, overlap=sw_overlap,
                        sw_batch_size=sw_batch_size, device=device, use_amp=(device.type == "cuda"),
                    )
                    probs_s = out_s["seg_probs"].numpy()
                    pred_s = np.argmax(probs_s, axis=0)
                    ua_s = out_s["u_a_map"].numpy()
                    ua_log_s = out_s["u_a_logits"].numpy()
                    ud_s = out_s["u_d_map"].numpy()
                    ud_log_s = out_s["u_d_logits"].numpy()
                    ud_case_s = float(out_s["u_d_case"].item())

                    if std_ckpt == dual_seg_ckpt:
                        probs_std_s = probs_s
                    else:
                        out_std_s = sliding_window_inference_3d(
                            std_model, shifted_vol, patch_size=patch_size, overlap=sw_overlap,
                            sw_batch_size=sw_batch_size, device=device, use_amp=(device.type == "cuda"),
                        )
                        probs_std_s = out_std_s["seg_probs"].numpy()
                    ent_s = -np.sum(probs_std_s * np.log(probs_std_s + 1e-7), axis=0) / np.log(4.0)

                    case_ud_scores.append(ud_case_s)
                    case_single_ent_scores.append(float(ent_s[sample_mask].mean()))
                    case_is_shifted.append(1)

                    shift_fail = ((pred_clean == consensus) & (pred_s != consensus)).astype(np.int32)

                    case_ids_vox.extend([case_id] * n_sel)
                    u_a_list.append(ua_s[sample_mask].ravel())
                    u_a_logits_list.append(ua_log_s[sample_mask].ravel())
                    u_d_list.append(ud_s[sample_mask].ravel())
                    u_d_logits_list.append(ud_log_s[sample_mask].ravel())
                    single_ent_list.append(ent_s[sample_mask].ravel())
                    true_amb_list.append(amb_bin[sample_mask].ravel())
                    true_shift_list.append(shift_gt_mask[sample_mask].ravel())
                    shift_induced_fail_list.append(shift_fail[sample_mask].ravel())

                    if shift_name not in per_shift_auc:
                        per_shift_auc[shift_name] = {"ud": [], "ent": [], "y": []}
                    per_shift_auc[shift_name]["ud"].append(np.concatenate([ud_c[sample_mask], ud_s[sample_mask]]))
                    per_shift_auc[shift_name]["ent"].append(np.concatenate([ent_c[sample_mask], ent_s[sample_mask]]))
                    per_shift_auc[shift_name]["y"].append(
                        np.concatenate([np.zeros(n_sel, dtype=np.int32), shift_gt_mask[sample_mask]])
                    )
                print(f"  [{c_idx+1}/{len(fv_ds)}] {case_id} full-volume clean + 5 shifts done.", flush=True)
    else:
        # Patch-level deterministic evaluation (legacy ROIs)
        val_dataset = CURVASDataset(
            data_dir=data_cfg["data_dir"],
            split="validation",
            cases=val_cases,
            patch_size=patch_size,
            samples_per_volume=5,
            roi_dir=roi_dir,
            augment=False,
            cache_in_ram=bool(data_cfg.get("cache_in_ram", True)),
        )
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
        print(f"Running Gate 4 v2 Audit on {len(val_cases)} validation cases ({len(val_loader)} patches)...")

        with torch.no_grad():
            for patch_idx, batch in enumerate(val_loader):
                case_id = batch["case_id"][0]
                images = batch["image"].to(device)
                consensus = batch["consensus"].cpu().numpy()[0]
                rater_entropy = batch["rater_entropy"].cpu().numpy()[0]

                # Clean forward
                out_clean = dual_model(images)
                probs_clean = F.softmax(out_clean["seg_logits"].float(), dim=1).cpu().numpy()[0]
                pred_clean = np.argmax(probs_clean, axis=0)
                ua_c = out_clean["u_a_map"].float().cpu().numpy()[0, 0]
                ua_log_c = out_clean["u_a_logits"].float().cpu().numpy()[0, 0]
                ud_c = out_clean["u_d_map"].float().cpu().numpy()[0, 0]
                ud_log_c = out_clean["u_d_logits"].float().cpu().numpy()[0, 0]
                ud_case_c = float(out_clean["u_d_case"].float().cpu().item())

                out_std_c = std_model(images)
                probs_std_c = F.softmax(out_std_c["seg_logits"].float(), dim=1).cpu().numpy()[0]
                ent_c = -np.sum(probs_std_c * np.log(probs_std_c + 1e-7), axis=0) / np.log(4.0)

                case_ud_scores.append(ud_case_c)
                case_single_ent_scores.append(float(ent_c.mean()))
                case_is_shifted.append(0)

                sample_mask = (consensus > 0) | (rater_entropy > 0.05) | (rng.rand(*consensus.shape) < 0.03)
                amb_bin = (rater_entropy > 0.15).astype(np.int32)

                n_sel = int(sample_mask.sum())
                case_ids_vox.extend([case_id] * n_sel)
                u_a_list.append(ua_c[sample_mask].ravel())
                u_a_logits_list.append(ua_log_c[sample_mask].ravel())
                u_d_list.append(ud_c[sample_mask].ravel())
                u_d_logits_list.append(ud_log_c[sample_mask].ravel())
                single_ent_list.append(ent_c[sample_mask].ravel())
                true_amb_list.append(amb_bin[sample_mask].ravel())
                true_shift_list.append(np.zeros(n_sel, dtype=np.int32))
                shift_induced_fail_list.append(np.zeros(n_sel, dtype=np.int32))

                shift_name = unseen_shifts[patch_idx % len(unseen_shifts)]
                shifted_imgs, shift_gt_mask = apply_unseen_eval_shift(images, shift_name, seed=5000 + patch_idx)

                out_s = dual_model(shifted_imgs)
                probs_s = F.softmax(out_s["seg_logits"].float(), dim=1).cpu().numpy()[0]
                pred_s = np.argmax(probs_s, axis=0)
                ua_s = out_s["u_a_map"].float().cpu().numpy()[0, 0]
                ua_log_s = out_s["u_a_logits"].float().cpu().numpy()[0, 0]
                ud_s = out_s["u_d_map"].float().cpu().numpy()[0, 0]
                ud_log_s = out_s["u_d_logits"].float().cpu().numpy()[0, 0]
                ud_case_s = float(out_s["u_d_case"].float().cpu().item())

                out_std_s = std_model(shifted_imgs)
                probs_std_s = F.softmax(out_std_s["seg_logits"].float(), dim=1).cpu().numpy()[0]
                ent_s = -np.sum(probs_std_s * np.log(probs_std_s + 1e-7), axis=0) / np.log(4.0)

                case_ud_scores.append(ud_case_s)
                case_single_ent_scores.append(float(ent_s.mean()))
                case_is_shifted.append(1)

                shift_fail = ((pred_clean == consensus) & (pred_s != consensus)).astype(np.int32)

                case_ids_vox.extend([case_id] * n_sel)
                u_a_list.append(ua_s[sample_mask].ravel())
                u_a_logits_list.append(ua_log_s[sample_mask].ravel())
                u_d_list.append(ud_s[sample_mask].ravel())
                u_d_logits_list.append(ud_log_s[sample_mask].ravel())
                single_ent_list.append(ent_s[sample_mask].ravel())
                true_amb_list.append(amb_bin[sample_mask].ravel())
                true_shift_list.append(shift_gt_mask[sample_mask].ravel())
                shift_induced_fail_list.append(shift_fail[sample_mask].ravel())

                if shift_name not in per_shift_auc:
                    per_shift_auc[shift_name] = {"ud": [], "ent": [], "y": []}
                per_shift_auc[shift_name]["ud"].append(np.concatenate([ud_c[sample_mask], ud_s[sample_mask]]))
                per_shift_auc[shift_name]["ent"].append(np.concatenate([ent_c[sample_mask], ent_s[sample_mask]]))
                per_shift_auc[shift_name]["y"].append(
                    np.concatenate([np.zeros(n_sel, dtype=np.int32), shift_gt_mask[sample_mask]])
                )

    u_a_arr = np.concatenate(u_a_list)
    u_a_logits_arr = np.concatenate(u_a_logits_list)
    u_d_arr = np.concatenate(u_d_list)
    u_d_logits_arr = np.concatenate(u_d_logits_list)
    single_ent_arr = np.concatenate(single_ent_list)
    true_amb_arr = np.concatenate(true_amb_list)
    true_shift_arr = np.concatenate(true_shift_list)
    shift_fail_arr = np.concatenate(shift_induced_fail_list)
    case_ids_arr = np.array(case_ids_vox)

    # Subsample deterministically for fast metrics
    max_n = 150000
    if len(u_a_arr) > max_n:
        idx = rng.choice(len(u_a_arr), size=max_n, replace=False)
        u_a_arr = u_a_arr[idx]
        u_a_logits_arr = u_a_logits_arr[idx]
        u_d_arr = u_d_arr[idx]
        u_d_logits_arr = u_d_logits_arr[idx]
        single_ent_arr = single_ent_arr[idx]
        true_amb_arr = true_amb_arr[idx]
        true_shift_arr = true_shift_arr[idx]
        shift_fail_arr = shift_fail_arr[idx]
        case_ids_arr = case_ids_arr[idx]

    # 1. Failure Mode A (Annotation Disagreement)
    auc_ua_amb = float(roc_auc_score(true_amb_arr, u_a_arr))
    auc_ent_amb = float(roc_auc_score(true_amb_arr, single_ent_arr))
    auc_ud_amb = float(roc_auc_score(true_amb_arr, u_d_arr))
    ap_ua_amb = float(average_precision_score(true_amb_arr, u_a_arr))
    ap_ent_amb = float(average_precision_score(true_amb_arr, single_ent_arr))

    # 2. Failure Mode D1 (Domain Shift Detection - Voxel & Case)
    auc_ud_shift = float(roc_auc_score(true_shift_arr, u_d_arr))
    auc_ent_shift = float(roc_auc_score(true_shift_arr, single_ent_arr))
    auc_ua_shift = float(roc_auc_score(true_shift_arr, u_a_arr))
    ap_ud_shift = float(average_precision_score(true_shift_arr, u_d_arr))
    ap_ent_shift = float(average_precision_score(true_shift_arr, single_ent_arr))

    auc_case_ud = float(roc_auc_score(case_is_shifted, case_ud_scores))
    auc_case_ent = float(roc_auc_score(case_is_shifted, case_single_ent_scores))

    # Failure Mode D2 (Shift-Induced Segmentation Collapse)
    if shift_fail_arr.sum() > 0:
        auc_ud_fail = float(roc_auc_score(shift_fail_arr, u_d_arr))
        auc_ent_fail = float(roc_auc_score(shift_fail_arr, single_ent_arr))
        # Combined risk score (U_A + U_D) for shift collapse
        auc_comb_fail = float(roc_auc_score(shift_fail_arr, 0.5 * (u_a_arr + u_d_arr)))
    else:
        auc_ud_fail = auc_ent_fail = auc_comb_fail = 0.0

    # Per-unseen-shift breakdown
    per_shift_summary = {}
    for sname, d in per_shift_auc.items():
        y_s = np.concatenate(d["y"])
        ud_s_all = np.concatenate(d["ud"])
        ent_s_all = np.concatenate(d["ent"])
        per_shift_summary[sname] = {
            "U_D_roc_auc": float(roc_auc_score(y_s, ud_s_all)),
            "single_entropy_roc_auc": float(roc_auc_score(y_s, ent_s_all)),
        }

    # 3. Separate Calibration using case-level split (no same-case voxel leakage)
    unique_cases = sorted(set(case_ids_arr.tolist()))
    split_k = max(1, len(unique_cases) // 2)
    fit_cases = set(unique_cases[:split_k])
    fit_mask = np.isin(case_ids_arr, list(fit_cases))
    test_mask = ~fit_mask if (~fit_mask).sum() > 0 else fit_mask

    cal_ua = PlattTemperatureScaler().fit(u_a_logits_arr[fit_mask], true_amb_arr[fit_mask])
    calib_ua = cal_ua.predict(u_a_logits_arr[test_mask])

    cal_ud = PlattTemperatureScaler().fit(u_d_logits_arr[fit_mask], true_shift_arr[fit_mask])
    calib_ud = cal_ud.predict(u_d_logits_arr[test_mask])

    test_amb = true_amb_arr[test_mask]
    test_shift = true_shift_arr[test_mask]

    raw_ua_ece = compute_binary_ece(u_a_arr[test_mask], test_amb)
    calib_ua_ece = compute_binary_ece(calib_ua, test_amb)
    calib_ua_brier = float(brier_score_loss(test_amb, calib_ua))

    raw_ud_ece = compute_binary_ece(u_d_arr[test_mask], test_shift)
    calib_ud_ece = compute_binary_ece(calib_ud, test_shift)
    calib_ud_brier = float(brier_score_loss(test_shift, calib_ud))

    # 4. 4-Way Clinical Triage Matrix & Disentanglement
    tau_a = float(np.median(calib_ua))
    tau_d = float(np.median(calib_ud))

    low_a = calib_ua < tau_a
    high_a = calib_ua >= tau_a
    low_d = calib_ud < tau_d
    high_d = calib_ud >= tau_d

    q1 = low_a & low_d
    q2 = high_a & low_d
    q3 = low_a & high_d
    q4 = high_a & high_d

    spearman_corr = float(spearmanr(calib_ua, calib_ud).statistic)

    def _safe_rate(arr, m):
        return float(arr[m].mean()) if m.sum() > 0 else 0.0

    q1_pct, q2_pct, q3_pct, q4_pct = (
        float(q1.mean() * 100.0),
        float(q2.mean() * 100.0),
        float(q3.mean() * 100.0),
        float(q4.mean() * 100.0),
    )

    gate4_passed = (
        (auc_ua_amb > auc_ent_amb)
        and (auc_ua_amb > auc_ud_amb)
        and (auc_ud_shift > auc_ent_shift)
        and (auc_ud_shift > auc_ua_shift)
        and (calib_ua_ece < 0.10)
        and (calib_ud_ece < 0.10)
        and (q2_pct >= 10.0)
        and (q3_pct >= 10.0)
    )

    gate4_report = {
        "dual_ckpt": dual_seg_ckpt,
        "std_ckpt": std_ckpt,
        "val_cases": val_cases,
        "failure_mode_aleatoric_ambiguity": {
            "target": "Inter-expert boundary disagreement (clean + unseen shifted)",
            "U_A_roc_auc": auc_ua_amb,
            "single_entropy_roc_auc": auc_ent_amb,
            "U_D_cross_roc_auc": auc_ud_amb,
            "U_A_pr_auc": ap_ua_amb,
            "single_entropy_pr_auc": ap_ent_amb,
            "improvement_delta_auc": auc_ua_amb - auc_ent_amb,
        },
        "failure_mode_epistemic_domain_shift": {
            "target": "Unseen domain shift detection (voxel & case) + shift collapse",
            "U_D_voxel_roc_auc": auc_ud_shift,
            "single_entropy_voxel_roc_auc": auc_ent_shift,
            "U_A_cross_voxel_roc_auc": auc_ua_shift,
            "U_D_voxel_pr_auc": ap_ud_shift,
            "single_entropy_voxel_pr_auc": ap_ent_shift,
            "U_D_case_roc_auc": auc_case_ud,
            "single_entropy_case_roc_auc": auc_case_ent,
            "shift_collapse_U_D_roc_auc": auc_ud_fail,
            "shift_collapse_combined_roc_auc": auc_comb_fail,
            "shift_collapse_single_entropy_roc_auc": auc_ent_fail,
            "per_unseen_shift_voxel_auc": per_shift_summary,
            "improvement_delta_voxel_auc": auc_ud_shift - auc_ent_shift,
        },
        "separate_calibration": {
            "fit_cases": sorted(list(fit_cases)),
            "test_cases": sorted(list(set(unique_cases) - fit_cases)),
            "U_A_temperature": cal_ua.temperature,
            "U_A_bias": cal_ua.bias,
            "U_A_raw_ece": raw_ua_ece,
            "U_A_calibrated_ece": calib_ua_ece,
            "U_A_calibrated_brier": calib_ua_brier,
            "U_D_temperature": cal_ud.temperature,
            "U_D_bias": cal_ud.bias,
            "U_D_raw_ece": raw_ud_ece,
            "U_D_calibrated_ece": calib_ud_ece,
            "U_D_calibrated_brier": calib_ud_brier,
        },
        "clinical_action_triage_matrix": {
            "threshold_tau_a": tau_a,
            "threshold_tau_d": tau_d,
            "spearman_corr_ua_ud": spearman_corr,
            "q1_routine_quality_pass_percent": q1_pct,
            "q2_boundary_focused_review_percent": q2_pct,
            "q3_domain_shift_escalation_percent": q3_pct,
            "q4_full_abstention_percent": q4_pct,
            "q1_disagreement_rate": _safe_rate(test_amb, q1),
            "q2_disagreement_rate": _safe_rate(test_amb, q2),
            "q3_disagreement_rate": _safe_rate(test_amb, q3),
            "q4_disagreement_rate": _safe_rate(test_amb, q4),
            "q1_shift_rate": _safe_rate(test_shift, q1),
            "q2_shift_rate": _safe_rate(test_shift, q2),
            "q3_shift_rate": _safe_rate(test_shift, q3),
            "q4_shift_rate": _safe_rate(test_shift, q4),
        },
        "gate4_verdict": "PASSED" if gate4_passed else "FAILED",
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(gate4_report, f, indent=2)

    print("\n" + "=" * 78)
    print("             GATE 4 (v2) — DISENTANGLEMENT & CALIBRATION AUDIT")
    print("=" * 78)
    print(f"1. FAILURE MODE A (Annotation Ambiguity, Clean + Unseen Shifted):")
    print(f"   - U_A ROC-AUC:            {auc_ua_amb:.4f} (PR-AUC: {ap_ua_amb:.4f})")
    print(f"   - Single Entropy ROC-AUC: {auc_ent_amb:.4f} (PR-AUC: {ap_ent_amb:.4f})")
    print(f"   - U_D Cross-Check AUC:    {auc_ud_amb:.4f}")
    print(f"2. FAILURE MODE D (Unseen Domain Shift Detection):")
    print(f"   - U_D Voxel ROC-AUC:      {auc_ud_shift:.4f} (PR-AUC: {ap_ud_shift:.4f})")
    print(f"   - Single Entropy AUC:     {auc_ent_shift:.4f} (PR-AUC: {ap_ent_shift:.4f})")
    print(f"   - U_A Cross-Check AUC:    {auc_ua_shift:.4f}")
    print(f"   - U_D Case-Level AUC:     {auc_case_ud:.4f} vs Entropy {auc_case_ent:.4f}")
    print(f"   - Shift-Collapse AUC:     U_D {auc_ud_fail:.4f} | Comb {auc_comb_fail:.4f} vs Entropy {auc_ent_fail:.4f}")
    print(f"3. SEPARATE CALIBRATION (Case-Split Held-Out):")
    print(f"   - U_A ECE: {raw_ua_ece:.4f} -> {calib_ua_ece:.4f} (Brier: {calib_ua_brier:.4f})")
    print(f"   - U_D ECE: {raw_ud_ece:.4f} -> {calib_ud_ece:.4f} (Brier: {calib_ud_brier:.4f})")
    print(f"4. 4-WAY CLINICAL TRIAGE MATRIX (Spearman(U_A, U_D) = {spearman_corr:+.3f}):")
    print(f"   - [Q1] Routine Pass:      {q1_pct:5.1f}% | Amb: {_safe_rate(test_amb, q1)*100:4.1f}% | Shift: {_safe_rate(test_shift, q1)*100:4.1f}%")
    print(f"   - [Q2] Boundary Review:   {q2_pct:5.1f}% | Amb: {_safe_rate(test_amb, q2)*100:4.1f}% | Shift: {_safe_rate(test_shift, q2)*100:4.1f}%")
    print(f"   - [Q3] Domain Escalation: {q3_pct:5.1f}% | Amb: {_safe_rate(test_amb, q3)*100:4.1f}% | Shift: {_safe_rate(test_shift, q3)*100:4.1f}%")
    print(f"   - [Q4] Full Abstention:   {q4_pct:5.1f}% | Amb: {_safe_rate(test_amb, q4)*100:4.1f}% | Shift: {_safe_rate(test_shift, q4)*100:4.1f}%")
    print("=" * 78)
    print(f"FINAL GATE 4 VERDICT: {gate4_report['gate4_verdict']}")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gate 4 Disentanglement & Calibration Audit")
    parser.add_argument("--dual_ckpt", default="checkpoints/exp6_dualseg_v2_20v5/best_model.pth")
    parser.add_argument("--std_ckpt", default="checkpoints/exp6_baseline_v2_20v5/best_model.pth")
    parser.add_argument("--config", default="configs/exp6_dualseg_v2_20v5.yaml")
    parser.add_argument("--out_json", default="results/gate4_v2_20v5_audit.json")
    parser.add_argument("--fullvol", action="store_true", help="Run leak-free full-volume sliding-window Gate 4 audit")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_gate4_audit(args.dual_ckpt, args.std_ckpt, args.config, args.out_json, device, fullvol=args.fullvol)
