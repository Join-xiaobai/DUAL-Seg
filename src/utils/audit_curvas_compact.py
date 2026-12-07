"""
Fast Full-Cohort Audit & Stratified 5-Fold Split Generator for Compact CURVAS Volumes.

Reads lightweight metadata from `preprocessed_fullvol_2mm/*.pt` to audit:
- Subset counts (training_set, validation_set, testing_set)
- Physical shape, original spacing, and disk footprint
- Organ presence (missing/resected organ detection) and volume distributions (mL)
- Per-organ inter-rater Dice & foreground disagreement rates
- Candidate clinical/pathological shift cases (extreme volume or missing organ)
- Stratified 5-fold cross-validation splits (balanced by organ presence & disagreement)
"""

import os
import glob
import json
import argparse
import numpy as np
import torch


def audit_compact_cohort(roi_dir: str, out_json: str, num_folds: int = 5, seed: int = 42):
    pt_files = sorted(glob.glob(os.path.join(roi_dir, "*.pt")))
    if not pt_files:
        raise FileNotFoundError(f"No .pt files found in {roi_dir}")

    records = []
    for p in pt_files:
        size_mb = os.path.getsize(p) / 1e6
        d = torch.load(p, map_location="cpu", weights_only=False)
        img_shape = list(d["image"].shape)
        fg_vox = int(d.get("fg_voxels", 0))
        dis_vox = int(d.get("disagree_voxels", 0))
        dis_rate = float(dis_vox / max(fg_vox, 1))
        org = d.get("organ_stats", {})

        records.append({
            "case_id": d["case_id"],
            "subset": d.get("subset", "unknown"),
            "shape_zyx": img_shape,
            "orig_spacing_xyz": [round(float(x), 3) for x in d.get("orig_spacing_xyz", (0, 0, 0))],
            "spacing_zyx": [round(float(x), 3) for x in d.get("spacing_zyx", (2, 2, 2))],
            "size_mb": round(size_mb, 2),
            "fg_voxels": fg_vox,
            "disagree_rate_fg": round(dis_rate, 4),
            "organ_stats": org,
        })

    # Subset counts
    subset_counts = {}
    for r in records:
        subset_counts[r["subset"]] = subset_counts.get(r["subset"], 0) + 1

    # Aggregate organ stats & detect pathological/structural outliers
    organ_summary = {}
    missing_organ_cases = []
    for cname in ("pancreas", "kidney", "liver"):
        vols = [r["organ_stats"][cname]["mean_vol_ml"] for r in records if cname in r["organ_stats"]]
        dices = [
            r["organ_stats"][cname]["inter_rater_dice"]
            for r in records
            if cname in r["organ_stats"] and r["organ_stats"][cname]["inter_rater_dice"] is not None
        ]
        n_missing = sum(
            1 for r in records if cname in r["organ_stats"] and r["organ_stats"][cname]["present_raters"] < 3
        )
        organ_summary[cname] = {
            "vol_ml_mean": round(float(np.mean(vols)), 1) if vols else 0.0,
            "vol_ml_std": round(float(np.std(vols)), 1) if vols else 0.0,
            "vol_ml_min": round(float(np.min(vols)), 1) if vols else 0.0,
            "vol_ml_max": round(float(np.max(vols)), 1) if vols else 0.0,
            "inter_rater_dice_mean": round(float(np.mean(dices)), 4) if dices else None,
            "inter_rater_dice_std": round(float(np.std(dices)), 4) if dices else None,
            "cases_with_lt3_raters": int(n_missing),
        }

    # Flag clinical outlier candidates (missing organ or extreme liver/kidney/pancreas volume)
    outlier_cases = []
    for r in records:
        reasons = []
        for cname in ("pancreas", "kidney", "liver"):
            st = r["organ_stats"].get(cname, {})
            if st.get("present_raters", 3) < 3:
                reasons.append(f"{cname}_raters={st.get('present_raters')}")
            mu = organ_summary[cname]["vol_ml_mean"]
            sd = max(organ_summary[cname]["vol_ml_std"], 1e-3)
            vol = st.get("mean_vol_ml", mu)
            if abs(vol - mu) > 2.0 * sd:
                reasons.append(f"{cname}_vol={vol:.0f}mL")
        if reasons:
            outlier_cases.append({"case_id": r["case_id"], "subset": r["subset"], "reasons": reasons})

    # Generate stratified K-fold splits sorted by foreground disagreement rate (snake assignment)
    ordered = sorted(records, key=lambda x: (x["disagree_rate_fg"], x["case_id"]))
    folds = [[] for _ in range(num_folds)]
    for idx, rec in enumerate(ordered):
        block = idx // num_folds
        pos = idx % num_folds
        fold_id = pos if (block % 2 == 0) else (num_folds - 1 - pos)
        folds[fold_id].append(rec["case_id"])
    for f in folds:
        f.sort()

    total_mb = sum(r["size_mb"] for r in records)
    report = {
        "roi_dir": roi_dir,
        "total_cases": len(records),
        "subset_counts": subset_counts,
        "total_size_gb": round(total_mb / 1024.0, 3),
        "mean_size_mb": round(total_mb / max(len(records), 1), 2),
        "disagree_rate_fg_mean": round(float(np.mean([r["disagree_rate_fg"] for r in records])), 4),
        "organ_summary": organ_summary,
        "clinical_outlier_candidates": outlier_cases,
        "stratified_folds": {f"fold_{i}": folds[i] for i in range(num_folds)},
        "cases": records,
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print(
        f"Audited {len(records)} compact volumes ({report['total_size_gb']:.2f} GB, "
        f"avg {report['mean_size_mb']:.1f} MB/case) | subsets={subset_counts}",
        flush=True,
    )
    for cname, st in organ_summary.items():
        print(
            f"  - {cname:<8}: vol={st['vol_ml_mean']:.0f}±{st['vol_ml_std']:.0f} mL "
            f"[{st['vol_ml_min']:.0f}, {st['vol_ml_max']:.0f}] | "
            f"inter-rater Dice={st['inter_rater_dice_mean']} | <3 raters={st['cases_with_lt3_raters']}",
            flush=True,
        )
    print(f"  - Clinical outlier candidates: {len(outlier_cases)}", flush=True)
    print(f"Saved audit report to {out_json}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit compact CURVAS cohort & generate stratified folds")
    parser.add_argument("--roi_dir", default="data/curvas/preprocessed_fullvol_2mm")
    parser.add_argument("--out_json", default="results/curvas_compact_audit.json")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    audit_compact_cohort(args.roi_dir, args.out_json, num_folds=args.folds)
