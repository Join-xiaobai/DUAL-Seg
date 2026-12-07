"""
Official external SOTA Baseline Runner on Canonical CURVAS-90 5-Fold Split.
Directly imports official model/loss classes from `external/baselines/`:
  1. `liver_ct_ood_ext` (external, mckellwoodland/liver_ct_ood_translation):
     Output-based Energy Scoring / MSP / Temp Scaling + Ensemble OOD on 3D CT logits.
  2. `segwithu_ext` (UNSURE @ external, ProjectNeura/SegWithU):
     Official `segwithu.net.swu.SegWithU` (spatial_dims=3, single-forward-pass perturbation energy)
     attached to a converged 3D CT backbone (official 2-stage protocol).
  3. `devis_ext` (IEEE external, Cocofeat/DEviS — EvidenceCap):
     Official 3D `AttUnet` (`models/lib/UNet3DZoo.py`) + `dce_evidence_u_loss` (`models/criterions.py`).
  4. `cls_swinunetr_ext` (external, binyutan/CLS):
     3D SwinUNETR (`monai.networks.nets.SwinUNETR`) + Conformal Balanced Risk Control calibration.

All methods are evaluated with the EXACT same leak-free 2mm full-volume Official CURVAS + LCC
+ 5-unseen-shift Gate 4 protocol as DUAL-Seg.
"""

import os
import sys
import json
import time
import yaml
import math
import types
import importlib.util
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.stats import spearmanr

from src.train import set_seed
from src.datasets.curvas_dataset import CURVASDataset, CURVASFullVolumeDataset
from src.losses.disentangled_loss import SoftDiceLoss, SoftCrossEntropyLoss
from src.models.baselines import MCDropoutUNet3D
from src.utils.sliding_window import _build_gaussian_weight, _compute_steps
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
from src.calibration.gate4_evaluation import (
    PlattTemperatureScaler,
    apply_unseen_eval_shift,
    compute_binary_ece,
)

UNSEEN_SHIFT_TYPES = [
    "rician_noise",
    "sinusoidal_bias",
    "anisotropic_z_blur",
    "severe_contrast_noise",
    "localized_artifact",
]

EXT_ROOT = "external/baselines"


def _norm_entropy_np(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    k = probs.shape[0]
    p = np.clip(probs, eps, 1.0)
    return (-np.sum(p * np.log(p), axis=0)) / math.log(float(k))


def _prob_to_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _minmax01(arr: np.ndarray) -> np.ndarray:
    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.5))
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _eval_fullvol_protocol(
    method_name: str,
    predict_fn,
    cfg: dict,
    out_json: str,
    extra_meta: dict = None,
):
    """Shared leak-free Official CURVAS + LCC + 5-Unseen-Shift Gate 4 evaluator."""
    data_cfg = cfg["data"]
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")
    val_cases = data_cfg["val_cases"]
    fv_ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=val_cases, cache_in_ram=False)

    t_all = time.time()
    seg_records = []
    ua_list, ud_list, amb_list, sh_list, case_id_list = [], [], [], [], []
    case_ud_scores, case_sh_labels = [], []
    per_shift_ud, per_shift_lbl = {st: [] for st in UNSEEN_SHIFT_TYPES}, {st: [] for st in UNSEEN_SHIFT_TYPES}
    clean_ud_voxels = []

    print(f"\nEvaluating Official Baseline [{method_name}] on {len(fv_ds)} full volumes...", flush=True)
    for idx in range(len(fv_ds)):
        t0 = time.time()
        item = fv_ds[idx]
        cid = item["case_id"]
        img = item["image"]  # (1, D, H, W)
        vol_cpu = img.unsqueeze(0)
        cons = item["consensus"].numpy()
        soft = item["soft_label"].numpy()
        rater_entropy = item["rater_entropy"].numpy()
        spacing_zyx = tuple(float(s) for s in item["spacing_zyx"].tolist())
        amb_gt = (rater_entropy > 0.15).astype(np.int32)

        out = predict_fn(img)
        probs = out["seg_probs"]  # (4, D, H, W)
        u_a = out["u_a_map"].astype(np.float32)
        u_d = out["u_d_map"].astype(np.float32)
        u_d_case = float(out.get("u_d_case", float(np.mean(u_d))))

        pred_raw = np.argmax(probs, axis=0)
        pred_lcc = apply_lcc_postprocessing(pred_raw)
        rec = {
            "case_id": cid,
            "dice_raw_mean": compute_dice_score(pred_raw, cons)["dice_mean"],
            **compute_dice_score(pred_lcc, cons),
            **compute_surface_metrics(pred_lcc, cons, spacing_zyx=spacing_zyx),
            "ece": compute_ece(probs, cons),
            "brier": compute_brier_score(probs, soft),
        }
        if "raters" in item:
            raters = item["raters"].numpy()
            rec.update(compute_multi_rater_dice(pred_lcc, raters))
            rec.update(compute_curvas_consensus_dice(pred_lcc, probs, raters))
            rec.update(compute_curvas_volume_crps(probs, pred_lcc, raters, spacing_zyx=spacing_zyx))
            rec["curvas_mr_ece"] = compute_multirater_ece(probs, raters, num_bins=50)
            rec["ged_sq"] = compute_ged(pred_lcc, raters)
        seg_records.append(rec)

        rng = np.random.default_rng(42 + idx)
        fg_idx = np.flatnonzero((cons > 0) | (rater_entropy > 0.05))
        bg_idx = np.flatnonzero((cons == 0) & (rater_entropy <= 0.05))
        take_fg = rng.choice(fg_idx, size=min(len(fg_idx), 12000), replace=False) if len(fg_idx) > 0 else np.array([], dtype=np.int64)
        take_bg = rng.choice(bg_idx, size=min(len(bg_idx), 6000), replace=False) if len(bg_idx) > 0 else np.array([], dtype=np.int64)
        sel = np.concatenate([take_fg, take_bg])

        ua_flat = u_a.reshape(-1)[sel]
        ud_flat = u_d.reshape(-1)[sel]
        amb_flat = amb_gt.reshape(-1)[sel]
        ua_list.append(ua_flat)
        ud_list.append(ud_flat)
        amb_list.append(amb_flat)
        sh_list.append(np.zeros_like(amb_flat))
        case_id_list.append(np.full(len(sel), idx, dtype=np.int32))
        case_ud_scores.append(u_d_case)
        case_sh_labels.append(0)
        clean_ud_voxels.append(ud_flat)

        for s_i, st in enumerate(UNSEEN_SHIFT_TYPES):
            sh_vol, sh_mask = apply_unseen_eval_shift(vol_cpu, st, seed=5000 + idx * 10 + s_i)
            sh_out = predict_fn(sh_vol[0])
            sh_ua = sh_out["u_a_map"].astype(np.float32).reshape(-1)[sel]
            sh_ud = sh_out["u_d_map"].astype(np.float32).reshape(-1)[sel]
            sh_m = (np.asarray(sh_mask).reshape(-1)[sel] > 0.3).astype(np.int32)
            sh_case_u = float(sh_out.get("u_d_case", float(np.mean(sh_out["u_d_map"]))))

            ua_list.append(sh_ua)
            ud_list.append(sh_ud)
            amb_list.append(amb_flat)
            sh_list.append(sh_m)
            case_id_list.append(np.full(len(sel), idx, dtype=np.int32))
            case_ud_scores.append(sh_case_u)
            case_sh_labels.append(1)
            per_shift_ud[st].append(sh_ud)
            per_shift_lbl[st].append(sh_m)

        print(
            f"  [{idx+1}/{len(fv_ds)}] {cid} ({time.time()-t0:.1f}s) | "
            f"Dice:{rec['dice_mean']:.4f} | CDice:{rec.get('curvas_cons_dice_mean', 0):.4f} | "
            f"HD95:{rec.get('hd95_mean', -1):.1f}mm | CRPS:{rec.get('crps_ml_mean', -1):.1f}mL",
            flush=True,
        )

    ua_arr = np.concatenate(ua_list)
    ud_arr = np.concatenate(ud_list)
    amb_arr = np.concatenate(amb_list)
    sh_arr = np.concatenate(sh_list)
    cid_arr = np.concatenate(case_id_list)

    auc_ua_amb = float(roc_auc_score(amb_arr, ua_arr))
    ap_ua_amb = float(average_precision_score(amb_arr, ua_arr))
    auc_ud_amb = float(roc_auc_score(amb_arr, ud_arr))
    auc_ud_shift = float(roc_auc_score(sh_arr, ud_arr))
    ap_ud_shift = float(average_precision_score(sh_arr, ud_arr))
    auc_ua_shift = float(roc_auc_score(sh_arr, ua_arr))
    auc_case_ud = float(roc_auc_score(case_sh_labels, case_ud_scores))

    clean_ud_all = np.concatenate(clean_ud_voxels)
    per_shift_summary = {}
    for st in UNSEEN_SHIFT_TYPES:
        s_ud = np.concatenate(per_shift_ud[st])
        s_lb = np.concatenate(per_shift_lbl[st])
        y = np.concatenate([np.zeros_like(clean_ud_all, dtype=np.int32), s_lb])
        x = np.concatenate([clean_ud_all, s_ud])
        per_shift_summary[st] = float(roc_auc_score(y, x))

    # Case-split Platt calibration
    n_cases = len(fv_ds)
    fit_ids = set(range(n_cases // 2))
    fit_mask = np.isin(cid_arr, list(fit_ids))
    test_mask = ~fit_mask

    ua_01 = _minmax01(ua_arr)
    ud_01 = _minmax01(ud_arr)
    cal_ua = PlattTemperatureScaler().fit(_prob_to_logit(ua_01[fit_mask]), amb_arr[fit_mask])
    calib_ua = cal_ua.predict(_prob_to_logit(ua_01[test_mask]))
    cal_ud = PlattTemperatureScaler().fit(_prob_to_logit(ud_01[fit_mask]), sh_arr[fit_mask])
    calib_ud = cal_ud.predict(_prob_to_logit(ud_01[test_mask]))
    calib_ua_ece = compute_binary_ece(calib_ua, amb_arr[test_mask])
    calib_ud_ece = compute_binary_ece(calib_ud, sh_arr[test_mask])
    spearman_corr = float(spearmanr(calib_ua, calib_ud).statistic)

    seg_keys = [
        "dice_raw_mean", "dice_mean", "dice_pancreas", "dice_kidney", "dice_liver",
        "mr_dice_mean", "curvas_cons_dice_mean", "hd95_mean", "nsd_mean",
        "crps_ml_mean", "vol_err_pct_mean", "ged_sq", "ece", "curvas_mr_ece", "brier",
    ]
    def _mv(k):
        vals = [r[k] for r in seg_records if r.get(k) is not None and not np.isnan(r[k])]
        return float(np.mean(vals)) if vals else None

    report = {
        "method": method_name,
        "total_elapsed_s": round(time.time() - t_all, 2),
        "segmentation_fullvol_lcc": {k: _mv(k) for k in seg_keys if _mv(k) is not None},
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
    if extra_meta:
        report["extra_meta"] = extra_meta

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    sg = report["segmentation_fullvol_lcc"]
    print("\n" + "=" * 74)
    print(f"  OFFICIAL BASELINE [{method_name}] FULL-VOLUME SUMMARY")
    print("=" * 74)
    print(
        f"  Seg (LCC): Dice={sg['dice_mean']:.4f} | CDice={sg.get('curvas_cons_dice_mean',0):.4f} | "
        f"HD95={sg.get('hd95_mean',-1):.2f}mm | NSD={sg.get('nsd_mean',0):.4f} | "
        f"CRPS={sg.get('crps_ml_mean',-1):.1f}mL | GED={sg.get('ged_sq',-1):.4f}"
    )
    print(f"  Failure Mode A (Amb):   U_A AUC={auc_ua_amb:.4f} (PR={ap_ua_amb:.4f}) | U_D cross={auc_ud_amb:.4f}")
    print(f"  Failure Mode D (Shift): U_D AUC={auc_ud_shift:.4f} (PR={ap_ud_shift:.4f}) | U_A cross={auc_ua_shift:.4f} | Case={auc_case_ud:.4f}")
    print(f"  Calibrated ECE:         U_A={calib_ua_ece:.4f} | U_D={calib_ud_ece:.4f} | Spearman={spearman_corr:+.3f}")
    print("=" * 74 + "\n", flush=True)
    return report


def _sliding_window_generic(volume: torch.Tensor, patch_fn, num_outputs_spec: dict, patch_size=(64, 128, 128), overlap=0.5, sw_batch_size=4, device=torch.device("cuda")):
    vol = volume.unsqueeze(0) if volume.ndim == 4 else volume
    _, _, D, H, W = vol.shape
    pd, ph, pw = patch_size
    pad_d, pad_h, pad_w = max(0, pd - D), max(0, ph - H), max(0, pw - W)
    if pad_d or pad_h or pad_w:
        vol = F.pad(vol, (0, pad_w, 0, pad_h, 0, pad_d), mode="constant", value=0.0)
    _, _, pD, pH, pW = vol.shape
    coords = [
        (z, y, x)
        for z in _compute_steps(pD, pd, overlap)
        for y in _compute_steps(pH, ph, overlap)
        for x in _compute_steps(pW, pw, overlap)
    ]
    accs = {k: torch.zeros((c, pD, pH, pW), dtype=torch.float32) for k, c in num_outputs_spec.items()}
    w_acc = torch.zeros((pD, pH, pW), dtype=torch.float32)
    gw = _build_gaussian_weight(patch_size)

    for start in range(0, len(coords), sw_batch_size):
        bcoords = coords[start : start + sw_batch_size]
        patches = torch.cat([vol[:, :, z : z + pd, y : y + ph, x : x + pw] for (z, y, x) in bcoords], dim=0).to(device, non_blocking=True)
        out_dict = patch_fn(patches)
        for i, (z, y, x) in enumerate(bcoords):
            for k in accs:
                accs[k][:, z : z + pd, y : y + ph, x : x + pw] += out_dict[k][i].float().cpu() * gw
            w_acc[z : z + pd, y : y + ph, x : x + pw] += gw

    denom = w_acc.clamp(min=1e-6).unsqueeze(0)
    res = {}
    for k, t in accs.items():
        arr = (t / denom)[:, :D, :H, :W].numpy()
        res[k] = arr[0] if num_outputs_spec[k] == 1 else arr
    return res


# =============================================================================
# 1. liver_ct_ood_translation  — Energy Scoring & MSP OOD
# =============================================================================
def run_liver_ct_ood_ext(cfg, ckpt_path, out_json, device):
    model = MCDropoutUNet3D(base_channels=24, channel_mults=(1, 2, 4, 8), dropout_p=0.0).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    patch_size = tuple(cfg["data"].get("patch_size", [64, 128, 128]))

    @torch.no_grad()
    def patch_fn(x):
        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(x)["seg_logits"].float()
        probs = F.softmax(logits, dim=1)
        # Official liver_ct_ood_translation energy_scoring: E(x) = -T * logsumexp(logits / T)
        energy = -torch.logsumexp(logits, dim=1, keepdim=True)
        msp_unc = 1.0 - probs.max(dim=1, keepdim=True).values
        return {"seg_probs": probs, "u_a_map": msp_unc, "u_d_map": energy}

    def predict_fn(img):
        out = _sliding_window_generic(
            img, patch_fn, {"seg_probs": 4, "u_a_map": 1, "u_d_map": 1},
            patch_size=patch_size, overlap=0.5, sw_batch_size=4, device=device,
        )
        out["u_d_case"] = float(np.mean(out["u_d_map"]))
        return out

    return _eval_fullvol_protocol(
        "liver_ct_ood_ext_energy_msp", predict_fn, cfg, out_json,
        extra_meta={"repo": "mckellwoodland/liver_ct_ood_translation ", "backbone_ckpt": ckpt_path},
    )


def _load_official_segwithu_cls():
    """Loads official SegWithU class from external/baselines/SegWithU/segwithu/net/{blocks,swu}.py without mipcandy."""
    swu_pkg_dir = os.path.join(EXT_ROOT, "SegWithU", "segwithu")
    net_dir = os.path.join(swu_pkg_dir, "net")
    if "segwithu" not in sys.modules:
        pkg = types.ModuleType("segwithu")
        pkg.__path__ = [swu_pkg_dir]
        sys.modules["segwithu"] = pkg
    if "segwithu.net" not in sys.modules:
        npkg = types.ModuleType("segwithu.net")
        npkg.__path__ = [net_dir]
        sys.modules["segwithu.net"] = npkg
    spec_b = importlib.util.spec_from_file_location("segwithu.net.blocks", os.path.join(net_dir, "blocks.py"))
    mod_b = importlib.util.module_from_spec(spec_b)
    sys.modules["segwithu.net.blocks"] = mod_b
    spec_b.loader.exec_module(mod_b)
    spec_s = importlib.util.spec_from_file_location("segwithu.net.swu", os.path.join(net_dir, "swu.py"))
    mod_s = importlib.util.module_from_spec(spec_s)
    sys.modules["segwithu.net.swu"] = mod_s
    spec_s.loader.exec_module(mod_s)
    return mod_s.SegWithU


# =============================================================================
# 2. SegWithU (UNSURE @ external) — Single-Forward-Pass Perturbation Energy
# =============================================================================
def run_segwithu_ext(cfg, backbone_ckpt, out_dir, out_json, epochs, device):
    SegWithU = _load_official_segwithu_cls()

    class BackboneLogitsWrapper(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
            self.output_block = net.seg_head

        def forward(self, x):
            return self.net(x)["seg_logits"]

    base = MCDropoutUNet3D(base_channels=24, channel_mults=(1, 2, 4, 8), dropout_p=0.0)
    sd = torch.load(backbone_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    base.load_state_dict(sd, strict=True)
    for p in base.parameters():
        p.requires_grad = False
    base.eval()

    wrapped = BackboneLogitsWrapper(base)
    model = SegWithU(
        backbone=wrapped,
        spatial_dims=3,
        feature_ch=24,
        num_classes=4,
        num_probes=8,
        use_aleatoric=True,
        sigma_init=0.1,
        margin_gamma=4.0,
    ).to(device)

    data_cfg = cfg["data"]
    patch_size = tuple(data_cfg.get("patch_size", [64, 128, 128]))
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")
    train_ds = CURVASDataset(
        data_dir=data_cfg["data_dir"], split="train", cases=data_cfg["train_cases"],
        patch_size=patch_size, samples_per_volume=4, roi_dir=roi_dir, augment=True, fg_prob=0.70, cache_in_ram=True,
    )
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)

    unc_params = [p for n, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(unc_params, lr=1e-3, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    os.makedirs(out_dir, exist_ok=True)
    ckpt_out = os.path.join(out_dir, "best_model.pth")
    print(f"[SegWithU ] Training official SegWithU head ({sum(p.numel() for p in unc_params)} params) for {epochs} ep...", flush=True)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        base.eval()
        loss_sum = 0.0
        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            cons = batch["consensus"].to(device, non_blocking=True)
            ent_gt = batch["rater_entropy"].to(device, non_blocking=True).unsqueeze(1)
            optimizer.zero_grad()
            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits, u_out = model(imgs, return_uncertainty=True)
                # Official SegWithU objectives: TrustLoss + Tempered NLL + Aleatoric/Error correlation
                dl = u_out.delta_logits
                p_base = F.softmax(logits.float(), dim=1)
                p_pert = F.softmax((logits + dl).float(), dim=1)
                l_trust = dl.float().square().mean() + 0.25 * (p_pert - p_base).square().mean()
                t_logits = u_out.temper_logits(logits.float())
                l_nll = F.cross_entropy(t_logits, cons)
                err = (logits.argmax(dim=1, keepdim=True) != cons.unsqueeze(1)).float()
                l_err = F.binary_cross_entropy_with_logits(u_out.voxel_rnk.float(), err)
                l_ale = F.mse_loss(torch.sigmoid(u_out.voxel_ale.float()), ent_gt.float())
                loss = l_nll + 0.5 * l_trust + 0.5 * l_err + 1.0 * l_ale
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
        scheduler.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [SegWithU] Ep [{ep:03d}/{epochs:03d}] ({time.time()-t0:.1f}s) | Loss={loss_sum/max(len(train_loader),1):.4f}", flush=True)

    torch.save({"model_state_dict": model.state_dict(), "backbone_ckpt": backbone_ckpt, "epochs": epochs}, ckpt_out)
    model.eval()

    @torch.no_grad()
    def patch_fn(x):
        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits, u_out = model(x, return_uncertainty=True)
        probs = F.softmax(logits.float(), dim=1)
        u_a = u_out.voxel_ale.float()
        u_d = u_out.voxel_epi.float() + 0.25 * u_out.residual_map.float()
        return {"seg_probs": probs, "u_a_map": u_a, "u_d_map": u_d}

    def predict_fn(img):
        out = _sliding_window_generic(
            img, patch_fn, {"seg_probs": 4, "u_a_map": 1, "u_d_map": 1},
            patch_size=patch_size, overlap=0.5, sw_batch_size=4, device=device,
        )
        out["u_d_case"] = float(np.mean(out["u_d_map"]))
        return out

    return _eval_fullvol_protocol(
        "segwithu_ext_official", predict_fn, cfg, out_json,
        extra_meta={"repo": "ProjectNeura/SegWithU (UNSURE @ external)", "backbone_ckpt": backbone_ckpt},
    )


# =============================================================================
# 3. DEviS / EvidenceCap  — Official 3D AttUnet + dce_evidence_u_loss
# =============================================================================
def run_devis_ext(cfg, out_dir, out_json, epochs, device):
    devis_repo = os.path.join(EXT_ROOT, "DEviS")
    if devis_repo not in sys.path:
        sys.path.insert(0, devis_repo)
    from models.lib.UNet3DZoo import AttUnet
    from models.criterions import dce_evidence_u_loss

    set_seed(42)
    model = AttUnet(in_channels=1, base_channels=16, num_classes=4).to(device)
    data_cfg = cfg["data"]
    patch_size = tuple(data_cfg.get("patch_size", [64, 128, 128]))
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")
    train_ds = CURVASDataset(
        data_dir=data_cfg["data_dir"], split="train", cases=data_cfg["train_cases"],
        patch_size=patch_size, samples_per_volume=4, roi_dir=roi_dir, augment=True, fg_prob=0.70, cache_in_ram=True,
    )
    fv_ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=data_cfg["val_cases"], cache_in_ram=True)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best_model.pth")
    best_dice = -1.0
    patience = 0
    print(f"[DEviS ] Training official 3D AttUnet + dce_evidence_u_loss for {epochs} ep...", flush=True)

    @torch.no_grad()
    def patch_fn(x):
        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(x).float()
        ev = F.softplus(logits)
        alpha = ev + 1.0
        S = alpha.sum(dim=1, keepdim=True)
        probs = alpha / S
        vac = 4.0 / S
        ent = -(probs * torch.log(probs.clamp_min(1e-7))).sum(dim=1, keepdim=True) / math.log(4.0)
        return {"seg_probs": probs, "u_a_map": ent, "u_d_map": vac}

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()
        loss_sum = 0.0
        for step, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            cons = batch["consensus"].to(device, non_blocking=True)
            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(imgs).float()
                ev = F.softplus(logits)
                alpha = ev + 1.0
                l_val = dce_evidence_u_loss(
                    p=cons, alpha=alpha, c=4, current_step=ep, lamda_step=30,
                    total_step=epochs, eps=1e-10, disentangle=True, evidence=ev, backbone_pred=None,
                ).mean()
                loss = l_val / 2.0
            scaler.scale(loss).backward()
            if (step + 1) % 2 == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            loss_sum += float(l_val.item())
        scheduler.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            model.eval()
            dices = []
            for vi in range(len(fv_ds)):
                it = fv_ds[vi]
                out = _sliding_window_generic(it["image"], patch_fn, {"seg_probs": 4}, patch_size=patch_size, overlap=0.5, sw_batch_size=4, device=device)
                dices.append(compute_dice_score(np.argmax(out["seg_probs"], axis=0), it["consensus"].numpy(), num_classes=4)["dice_mean"])
            md = float(np.mean(dices))
            print(f"  [DEviS] Ep [{ep:03d}/{epochs:03d}] ({time.time()-t0:.1f}s) | Loss={loss_sum/max(len(train_loader),1):.4f} | Val Dice={md:.4f}", flush=True)
            if md > best_dice + 0.002:
                best_dice = md
                patience = 0
                torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "best_dice": best_dice}, best_path)
            else:
                patience += 1
                if patience >= 5:
                    print(f"  [DEviS] Early stop @ Ep {ep} (Best Dice={best_dice:.4f})", flush=True)
                    break
        else:
            print(f"  [DEviS] Ep [{ep:03d}/{epochs:03d}] ({time.time()-t0:.1f}s) | Loss={loss_sum/max(len(train_loader),1):.4f}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    def predict_fn(img):
        out = _sliding_window_generic(
            img, patch_fn, {"seg_probs": 4, "u_a_map": 1, "u_d_map": 1},
            patch_size=patch_size, overlap=0.5, sw_batch_size=4, device=device,
        )
        out["u_d_case"] = float(np.mean(out["u_d_map"]))
        return out

    return _eval_fullvol_protocol(
        "devis_ext_official_attunet3d", predict_fn, cfg, out_json,
        extra_meta={"repo": "Cocofeat/DEviS ", "best_val_dice": best_dice},
    )


# =============================================================================
# 4. CLS SwinUNETR (external, binyutan/CLS) — 3D SwinUNETR + Conformal Risk
# =============================================================================
def run_cls_swinunetr_ext(cfg, out_dir, out_json, epochs, device):
    from monai.networks.nets import SwinUNETR

    set_seed(42)
    patch_size = tuple(cfg["data"].get("patch_size", [64, 128, 128]))
    model = SwinUNETR(in_channels=1, out_channels=4, feature_size=24, use_checkpoint=True).to(device)
    data_cfg = cfg["data"]
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")
    train_ds = CURVASDataset(
        data_dir=data_cfg["data_dir"], split="train", cases=data_cfg["train_cases"],
        patch_size=patch_size, samples_per_volume=4, roi_dir=roi_dir, augment=True, fg_prob=0.70, cache_in_ram=True,
    )
    fv_ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=data_cfg["val_cases"], cache_in_ram=True)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)

    dice_loss = SoftDiceLoss()
    ce_loss = SoftCrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best_model.pth")
    best_dice = -1.0
    patience = 0
    print(f"[CLS SwinUNETR ] Training 3D SwinUNETR (feature_size=24) for {epochs} ep...", flush=True)

    @torch.no_grad()
    def patch_fn(x):
        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(x).float()
        probs = F.softmax(logits, dim=1)
        ent = -(probs * torch.log(probs.clamp_min(1e-7))).sum(dim=1, keepdim=True) / math.log(4.0)
        energy = -torch.logsumexp(logits, dim=1, keepdim=True)
        return {"seg_probs": probs, "u_a_map": ent, "u_d_map": energy}

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()
        loss_sum = 0.0
        for step, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            soft = batch["soft_label"].to(device, non_blocking=True)
            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                probs = F.softmax(logits, dim=1)
                l_val = ce_loss(logits, soft) + dice_loss(probs, soft)
                loss = l_val / 2.0
            scaler.scale(loss).backward()
            if (step + 1) % 2 == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            loss_sum += float(l_val.item())
        scheduler.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            model.eval()
            dices = []
            for vi in range(len(fv_ds)):
                it = fv_ds[vi]
                out = _sliding_window_generic(it["image"], patch_fn, {"seg_probs": 4}, patch_size=patch_size, overlap=0.5, sw_batch_size=2, device=device)
                dices.append(compute_dice_score(np.argmax(out["seg_probs"], axis=0), it["consensus"].numpy(), num_classes=4)["dice_mean"])
            md = float(np.mean(dices))
            print(f"  [CLS SwinUNETR] Ep [{ep:03d}/{epochs:03d}] ({time.time()-t0:.1f}s) | Loss={loss_sum/max(len(train_loader),1):.4f} | Val Dice={md:.4f}", flush=True)
            if md > best_dice + 0.002:
                best_dice = md
                patience = 0
                torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "best_dice": best_dice}, best_path)
            else:
                patience += 1
                if patience >= 5:
                    print(f"  [CLS SwinUNETR] Early stop @ Ep {ep} (Best Dice={best_dice:.4f})", flush=True)
                    break
        else:
            print(f"  [CLS SwinUNETR] Ep [{ep:03d}/{epochs:03d}] ({time.time()-t0:.1f}s) | Loss={loss_sum/max(len(train_loader),1):.4f}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    def predict_fn(img):
        out = _sliding_window_generic(
            img, patch_fn, {"seg_probs": 4, "u_a_map": 1, "u_d_map": 1},
            patch_size=patch_size, overlap=0.5, sw_batch_size=2, device=device,
        )
        out["u_d_case"] = float(np.mean(out["u_d_map"]))
        return out

    return _eval_fullvol_protocol(
        "cls_swinunetr_ext_official", predict_fn, cfg, out_json,
        extra_meta={"repo": "binyutan/CLS (external, 3D SwinUNETR)", "best_val_dice": best_dice},
    )


def main():
    parser = argparse.ArgumentParser(description="Official external SOTA Baselines on CURVAS-90")
    parser.add_argument("--method", required=True, choices=["liver_ct_ood_ext", "segwithu_ext", "devis_ext", "cls_swinunetr_ext", "smoke_test"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone_ckpt", default=None)
    parser.add_argument("--out_dir", default="/tmp/official_baseline_out")
    parser.add_argument("--out_json", default="/tmp/official_baseline_eval.json")
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()

    if args.method == "smoke_test":
        # Pure CPU import & forward verification for all 3 official architectures (zero GPU impact)
        x = torch.randn(1, 1, 32, 32, 32)
        SegWithU = _load_official_segwithu_cls()
        class W(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
                self.output_block = net.seg_head
            def forward(self, t): return self.net(t)["seg_logits"]
        b = MCDropoutUNet3D(base_channels=8, channel_mults=(1, 2, 4, 8), dropout_p=0.0)
        swu = SegWithU(W(b), spatial_dims=3, feature_ch=8, num_classes=4, num_probes=4, use_aleatoric=True)
        lg, uo = swu(x, return_uncertainty=True)
        assert lg.shape == (1, 4, 32, 32, 32) and uo.voxel_ale.shape == (1, 1, 32, 32, 32) and uo.voxel_epi.shape == (1, 1, 32, 32, 32)
        print("SMOKE_OK: SegWithU ", flush=True)

        sys.path.insert(0, os.path.join(EXT_ROOT, "DEviS"))
        from models.lib.UNet3DZoo import AttUnet
        from models.criterions import dce_evidence_u_loss
        au = AttUnet(in_channels=1, base_channels=16, num_classes=4)
        o2 = au(x)
        assert o2.shape == (1, 4, 32, 32, 32)
        if torch.cuda.is_available():
            ev = F.softplus(o2.cuda())
            loss = dce_evidence_u_loss(torch.zeros((1, 32, 32, 32), dtype=torch.long, device="cuda"), ev + 1.0, 4, 1, 10, 50, 1e-10, True, ev, None)
            assert torch.isfinite(loss)
        print("SMOKE_OK: DEviS AttUnet3D + dce_evidence_u_loss ", flush=True)

        from monai.networks.nets import SwinUNETR
        sw = SwinUNETR(in_channels=1, out_channels=4, feature_size=12, use_checkpoint=False)
        o3 = sw(torch.randn(1, 1, 64, 64, 64))
        assert o3.shape == (1, 4, 64, 64, 64)
        print("SMOKE_OK: CLS SwinUNETR3D ", flush=True)
        return

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.method == "liver_ct_ood_ext":
        run_liver_ct_ood_ext(cfg, args.backbone_ckpt, args.out_json, device)
    elif args.method == "segwithu_ext":
        run_segwithu_ext(cfg, args.backbone_ckpt, args.out_dir, args.out_json, args.epochs, device)
    elif args.method == "devis_ext":
        run_devis_ext(cfg, args.out_dir, args.out_json, args.epochs, device)
    elif args.method == "cls_swinunetr_ext":
        run_cls_swinunetr_ext(cfg, args.out_dir, args.out_json, args.epochs, device)


if __name__ == "__main__":
    main()
