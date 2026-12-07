"""
Leak-Free Full-Volume 3D Sliding-Window Evaluation for DUAL-Seg (Official CURVAS Aligned).

Computes clinical physical-scale, probabilistic, and official CURVAS metrics across
complete CT body volumes (ZERO ground-truth bounding box cropping at inference):
- Consensus Dice, Multi-Rater Mean Dice, and Official CURVAS Consensus-Region Dice
- Official CURVAS Probabilistic Volume CRPS (mL) & Organ Volume Error (mL / %)
- Official CURVAS Multi-Rater ECE (50 bins), Consensus ECE, and Brier Score
- Physical HD95 (mm) and NSD @ 2.0 mm (both raw and anatomical LCC post-processed)
- Generalized Energy Distance (GED^2) against all 3 expert annotations
"""

import os
import json
import time
import yaml
import argparse
import numpy as np
import torch

from src.datasets.curvas_dataset import CURVASFullVolumeDataset
from src.calibration.gate4_evaluation import _load_model_from_ckpt
from src.utils.sliding_window import sliding_window_inference_3d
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


def evaluate_full_volumes(
    ckpt_path: str,
    roi_dir: str,
    cases,
    patch_size=(64, 128, 128),
    overlap=0.5,
    sw_batch_size=4,
    use_lcc: bool = True,
    lcc_min_rel_ratio: float = 0.05,
    out_json=None,
    device=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _load_model_from_ckpt(ckpt_path, device)
    ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=cases, cache_in_ram=False)
    print(
        f"Full-volume sliding-window eval on {len(ds)} cases "
        f"(patch={patch_size}, overlap={overlap}, lcc={use_lcc})...",
        flush=True,
    )

    per_case = []
    t_all = time.time()
    for i in range(len(ds)):
        t0 = time.time()
        item = ds[i]
        cid = item["case_id"]
        img = item["image"]
        consensus = item["consensus"].numpy()
        soft_label = item["soft_label"].numpy()
        spacing_zyx = tuple(float(s) for s in item["spacing_zyx"].tolist())

        out = sliding_window_inference_3d(
            model,
            img,
            patch_size=patch_size,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            device=device,
            use_amp=(device.type == "cuda"),
        )
        probs = out["seg_probs"].numpy()
        pred_raw = np.argmax(probs, axis=0)
        pred = apply_lcc_postprocessing(pred_raw, min_rel_ratio=lcc_min_rel_ratio) if use_lcc else pred_raw

        dice = compute_dice_score(pred, consensus, num_classes=4)
        dice_raw = compute_dice_score(pred_raw, consensus, num_classes=4)
        surf = compute_surface_metrics(pred, consensus, spacing_zyx=spacing_zyx, num_classes=4, nsd_tolerance_mm=2.0)
        ece = compute_ece(probs, consensus)
        brier = compute_brier_score(probs, soft_label)

        rec = {
            "case_id": cid,
            "shape_zyx": list(consensus.shape),
            "spacing_zyx": list(spacing_zyx),
            "num_windows": int(out["num_windows"]),
            "elapsed_s": round(time.time() - t0, 2),
            "u_d_case": float(out["u_d_case"].item()),
            "dice_raw_mean": dice_raw["dice_mean"],
            "ece": ece,
            "brier": brier,
            **dice,
            **surf,
        }
        if "raters" in item:
            raters = item["raters"].numpy()
            rec.update(compute_multi_rater_dice(pred, raters, num_classes=4))
            rec.update(compute_curvas_consensus_dice(pred, probs, raters, num_classes=4))
            rec.update(compute_curvas_volume_crps(probs, pred, raters, spacing_zyx=spacing_zyx, num_classes=4))
            rec["curvas_mr_ece"] = compute_multirater_ece(probs, raters, num_bins=50)
            rec["ged_sq"] = compute_ged(pred, raters, num_classes=4)

        per_case.append(rec)
        print(
            f"  [{i+1:02d}/{len(ds):02d}] {cid} ({rec['elapsed_s']:.1f}s) | "
            f"Dice:{rec['dice_mean']:.4f} (P:{rec['dice_pancreas']:.3f}, K:{rec['dice_kidney']:.3f}, L:{rec['dice_liver']:.3f}) | "
            f"CURVAS-CDice:{rec.get('curvas_cons_dice_mean', -1):.4f} | "
            f"HD95:{rec['hd95_mean'] if rec['hd95_mean'] is not None else -1:.1f}mm | "
            f"NSD:{rec['nsd_mean']:.3f} | CRPS:{rec.get('crps_ml_mean', -1):.1f}mL | "
            f"VolErr:{rec.get('vol_err_pct_mean', -1):.1f}% | GED:{rec.get('ged_sq', -1):.4f}",
            flush=True,
        )

    def _mean_valid(key):
        vals = [r[key] for r in per_case if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    agg_keys = [
        "dice_raw_mean", "dice_mean", "dice_pancreas", "dice_kidney", "dice_liver",
        "mr_dice_mean", "mr_dice_pancreas", "mr_dice_kidney", "mr_dice_liver",
        "curvas_cons_dice_mean", "curvas_cons_dice_pancreas", "curvas_cons_dice_kidney", "curvas_cons_dice_liver",
        "curvas_cons_conf_mean",
        "hd95_mean", "hd95_pancreas", "hd95_kidney", "hd95_liver",
        "nsd_mean", "nsd_pancreas", "nsd_kidney", "nsd_liver",
        "crps_ml_mean", "crps_ml_pancreas", "crps_ml_kidney", "crps_ml_liver",
        "vol_err_ml_mean", "vol_err_pct_mean", "vol_err_pct_pancreas", "vol_err_pct_kidney", "vol_err_pct_liver",
        "ged_sq", "ece", "curvas_mr_ece", "brier",
    ]
    summary = {
        "ckpt_path": ckpt_path,
        "roi_dir": roi_dir,
        "num_cases": len(per_case),
        "patch_size": list(patch_size),
        "overlap": overlap,
        "use_lcc": use_lcc,
        "lcc_min_rel_ratio": lcc_min_rel_ratio,
        "total_elapsed_s": round(time.time() - t_all, 2),
        "aggregate": {k: _mean_valid(k) for k in agg_keys if _mean_valid(k) is not None},
        "per_case": per_case,
    }

    if out_json:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved full-volume report to {out_json}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leak-free full-volume sliding-window evaluation (CURVAS aligned)")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--roi_dir", default="data/curvas/preprocessed_fullvol_2mm")
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--patch_size", nargs=3, type=int, default=[64, 128, 128])
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--sw_batch_size", type=int, default=4)
    parser.add_argument("--no_lcc", action="store_true", help="Disable anatomical largest connected component filtering")
    parser.add_argument("--lcc_min_rel_ratio", type=float, default=0.05, help="Minimum relative volume ratio for bilateral kidney LCC pruning")
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    cases = args.cases
    roi_dir = args.roi_dir
    patch_size = tuple(args.patch_size)
    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        if cases is None:
            cases = cfg["data"].get("val_cases")
        if cfg["data"].get("roi_dir"):
            roi_dir = cfg["data"]["roi_dir"]
        if cfg["data"].get("patch_size"):
            patch_size = tuple(cfg["data"]["patch_size"])

    evaluate_full_volumes(
        ckpt_path=args.ckpt,
        roi_dir=roi_dir,
        cases=cases,
        patch_size=patch_size,
        overlap=args.overlap,
        sw_batch_size=args.sw_batch_size,
        use_lcc=(not args.no_lcc),
        lcc_min_rel_ratio=args.lcc_min_rel_ratio,
        out_json=args.out_json,
    )
