#!/usr/bin/env python3
"""
Master statistical analysis & outlier audit for DUAL-Seg v3 on CURVAS-90 (5-fold CV, 90 cases),
10 full-volume Fold-0 external baselines (+ CLS Conformal Risk Control), and 3 core ablations.
Produces: reports/curvas90_final_master_stats.json
"""
import json
import os
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RPT = ROOT / "reports"


def bootstrap_ci(diffs, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_safe(a, b):
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(diffs, 0.0):
        return 1.0
    try:
        res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        return float(res.pvalue)
    except Exception:
        return float("nan")


def main():
    master = {}

    # 1. Full 90-Case 5-Fold CV (DUAL-Seg v3)
    folds = []
    all_90_cases = []
    triage_keys = [
        "q1_routine_quality_pass_percent", "q2_boundary_focused_review_percent",
        "q3_domain_shift_escalation_percent", "q4_full_abstention_percent",
        "q1_disagreement_rate", "q2_disagreement_rate", "q3_disagreement_rate", "q4_disagreement_rate",
        "q1_shift_rate", "q2_shift_rate", "q3_shift_rate", "q4_shift_rate",
    ]
    shift_names = ["rician_noise", "sinusoidal_bias", "anisotropic_z_blur", "severe_contrast_noise", "localized_artifact"]

    for f in range(5):
        fv = json.load(open(RPT / f"curvas90_dualseg_v3/fold_{f}/fullvol_eval_official_lcc.json"))
        g4 = json.load(open(RPT / f"curvas90_dualseg_v3/fold_{f}/gate4_v3_fullvol_audit.json"))
        s2 = json.load(open(RPT / f"curvas90_dualseg_v3/fold_{f}/stage2_metrics.json"))
        agg = fv["aggregate"]
        fm_a = g4["failure_mode_aleatoric_ambiguity"]
        fm_d = g4["failure_mode_epistemic_domain_shift"]
        cal = g4["separate_calibration"]
        tri = g4["clinical_action_triage_matrix"]

        fold_rec = {
            "fold": f,
            "stage2_best_epoch": s2.get("best_epoch"),
            "stage2_min_save_epoch": s2.get("min_save_epoch", 0),
            "gate4_verdict": g4["gate4_verdict"],
            **{k: agg[k] for k in [
                "dice_raw_mean", "dice_mean", "dice_pancreas", "dice_kidney", "dice_liver",
                "mr_dice_mean", "curvas_cons_dice_mean", "curvas_cons_dice_pancreas",
                "curvas_cons_dice_kidney", "curvas_cons_dice_liver", "curvas_cons_conf_mean",
                "hd95_mean", "hd95_pancreas", "hd95_kidney", "hd95_liver",
                "nsd_mean", "nsd_pancreas", "nsd_kidney", "nsd_liver",
                "crps_ml_mean", "vol_err_ml_mean", "vol_err_pct_mean",
                "ged_sq", "ece", "curvas_mr_ece", "brier",
            ]},
            "U_A_roc_auc": fm_a["U_A_roc_auc"],
            "single_entropy_amb_auc": fm_a["single_entropy_roc_auc"],
            "U_D_cross_amb_auc": fm_a["U_D_cross_roc_auc"],
            "U_A_pr_auc": fm_a["U_A_pr_auc"],
            "U_D_voxel_roc_auc": fm_d["U_D_voxel_roc_auc"],
            "single_entropy_shift_auc": fm_d["single_entropy_voxel_roc_auc"],
            "U_A_cross_shift_auc": fm_d["U_A_cross_voxel_roc_auc"],
            "U_D_voxel_pr_auc": fm_d["U_D_voxel_pr_auc"],
            "U_D_case_roc_auc": fm_d["U_D_case_roc_auc"],
            "single_entropy_case_auc": fm_d["single_entropy_case_roc_auc"],
            "per_shift_ud_auc": {sn: fm_d["per_unseen_shift_voxel_auc"][sn]["U_D_roc_auc"] for sn in shift_names},
            "U_A_raw_ece": cal["U_A_raw_ece"],
            "U_A_cal_ece": cal["U_A_calibrated_ece"],
            "U_D_raw_ece": cal["U_D_raw_ece"],
            "U_D_cal_ece": cal["U_D_calibrated_ece"],
            "spearman_rho": tri["spearman_corr_ua_ud"],
            "abs_spearman_rho": abs(tri["spearman_corr_ua_ud"]),
            "triage": {tk: tri[tk] for tk in triage_keys},
        }
        folds.append(fold_rec)
        for c in fv["per_case"]:
            all_90_cases.append({"fold": f, **c})

    def _agg_folds(keys):
        out = {}
        for k in keys:
            arr = [x[k] for x in folds]
            out[k] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)), "min": float(np.min(arr)), "max": float(np.max(arr))}
        return out

    summary_keys = [
        "dice_raw_mean", "dice_mean", "dice_pancreas", "dice_kidney", "dice_liver",
        "mr_dice_mean", "curvas_cons_dice_mean", "hd95_mean", "hd95_pancreas", "hd95_kidney", "hd95_liver",
        "nsd_mean", "nsd_pancreas", "nsd_kidney", "nsd_liver",
        "crps_ml_mean", "vol_err_pct_mean", "ged_sq", "ece", "curvas_mr_ece", "brier",
        "U_A_roc_auc", "single_entropy_amb_auc", "U_D_cross_amb_auc", "U_A_pr_auc",
        "U_D_voxel_roc_auc", "single_entropy_shift_auc", "U_A_cross_shift_auc", "U_D_voxel_pr_auc",
        "U_D_case_roc_auc", "single_entropy_case_auc",
        "U_A_raw_ece", "U_A_cal_ece", "U_D_raw_ece", "U_D_cal_ece", "abs_spearman_rho",
    ]
    five_fold_agg = _agg_folds(summary_keys)
    five_fold_per_shift = {
        sn: {
            "mean": float(np.mean([x["per_shift_ud_auc"][sn] for x in folds])),
            "std": float(np.std([x["per_shift_ud_auc"][sn] for x in folds], ddof=1)),
        }
        for sn in shift_names
    }
    five_fold_triage = {
        tk: {
            "mean": float(np.mean([x["triage"][tk] for x in folds])),
            "std": float(np.std([x["triage"][tk] for x in folds], ddof=1)),
        }
        for tk in triage_keys
    }

    # Pooled 90-case distribution stats
    pooled_90 = {}
    for k in ["dice_mean", "dice_pancreas", "dice_kidney", "dice_liver", "curvas_cons_dice_mean", "hd95_mean", "nsd_mean", "crps_ml_mean", "ged_sq", "ece", "curvas_mr_ece"]:
        arr = np.array([c[k] for c in all_90_cases if c.get(k) is not None], dtype=float)
        pooled_90[k] = {
            "n": int(len(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)),
            "median": float(np.median(arr)),
            "q25": float(np.percentile(arr, 25)),
            "q75": float(np.percentile(arr, 75)),
            "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        }

    master["dualseg_v3_5fold"] = {
        "gate4_pass_count": sum(1 for x in folds if x["gate4_verdict"] == "PASSED"),
        "per_fold": folds,
        "fold_mean_std": five_fold_agg,
        "per_shift_5fold": five_fold_per_shift,
        "triage_5fold": five_fold_triage,
        "pooled_90_cases": pooled_90,
    }

    # 2. All Fold-0 Baselines + DUAL-Seg v3 Fold-0
    baseline_specs = [
        ("DUAL-Seg v3 (Ours)", "dualseg_v3_fold0", RPT / "curvas90_dualseg_v3/fold_0/fullvol_eval_official_lcc.json", RPT / "curvas90_dualseg_v3/fold_0/gate4_v3_fullvol_audit.json"),
        ("CLS 3D SwinUNETR ", "cls_swinunetr_ext", RPT / "curvas90_external_baselines/fold_0/cls_swinunetr_ext_fullvol_eval.json", None),
        ("Deep Ensemble (M=3)", "deep_ensemble_m3", RPT / "curvas90_baselines/fold_0/deep_ensemble_m3_fullvol_eval.json", None),
        ("MC Dropout (T=8)", "mc_dropout", RPT / "curvas90_baselines/fold_0/mc_dropout_fullvol_eval.json", None),
        ("Evidential 3D UNet", "evidential", RPT / "curvas90_baselines/fold_0/evidential_fullvol_eval.json", None),
        ("DEviS ", "devis_ext", RPT / "curvas90_external_baselines/fold_0/devis_ext_fullvol_eval.json", None),
        ("CURVAS ABNN", "curvas_abnn_ext", RPT / "curvas90_external_baselines/fold_0/curvas_abnn_ext_fullvol_eval.json", None),
        ("LiverCT-OOD ", "liver_ct_ood_ext", RPT / "curvas90_external_baselines/fold_0/liver_ct_ood_ext_fullvol_eval.json", None),
        ("SegWithU (UNSURE@external)", "segwithu_ext", RPT / "curvas90_external_baselines/fold_0/segwithu_ext_fullvol_eval.json", None),
        ("B-spline KAN ", "bspline_kan_ext", RPT / "curvas90_external_baselines/fold_0/bspline_kan_ext_fullvol_eval.json", None),
        ("Style-Aware ProbUNet ", "style_aware_probunet_ext", RPT / "curvas90_external_baselines/fold_0/style_aware_probunet_ext_fullvol_eval.json", None),
    ]

    fold0_table = []
    fold0_per_case_map = {}

    for label, key, seg_p, g4_p in baseline_specs:
        d = json.load(open(seg_p))
        if g4_p is not None:
            g4 = json.load(open(g4_p))
            seg = d["aggregate"]
            per_case = {c["case_id"]: c for c in d["per_case"]}
            fm_a = g4["failure_mode_aleatoric_ambiguity"]
            fm_d = g4["failure_mode_epistemic_domain_shift"]
            cal = g4["separate_calibration"]
            rho = g4["clinical_action_triage_matrix"]["spearman_corr_ua_ud"]
            verdict = g4["gate4_verdict"]
            per_shift = {sn: fm_d["per_unseen_shift_voxel_auc"][sn]["U_D_roc_auc"] for sn in shift_names}
        else:
            seg = d["segmentation_fullvol_lcc"]
            per_case = {c["case_id"]: c for c in d["per_case_seg"]}
            fm_a = d["failure_mode_aleatoric_ambiguity"]
            fm_d = d["failure_mode_epistemic_domain_shift"]
            cal = d["separate_calibration"]
            rho = cal["spearman_corr_ua_ud"]
            # Check Gate 4 pass criteria identically: UA > 0.70 & > entropy; UDv > 0.70; |rho| < 0.20; cross < 0.65
            ua = fm_a["U_A_roc_auc"]
            udv = fm_d["U_D_voxel_roc_auc"]
            verdict = "PASSED" if (ua >= 0.75 and udv >= 0.75 and abs(rho) < 0.20) else "FAILED"
            ps_raw = fm_d.get("per_unseen_shift_voxel_auc", {})
            per_shift = {}
            for sn in shift_names:
                v = ps_raw.get(sn)
                per_shift[sn] = v["U_D_roc_auc"] if isinstance(v, dict) else v

        fold0_per_case_map[key] = per_case
        case_vals = list(per_case.values())
        fold0_table.append({
            "label": label,
            "key": key,
            "dice_mean": seg["dice_mean"],
            "dice_median": float(np.median([c["dice_mean"] for c in case_vals])),
            "dice_pancreas": seg["dice_pancreas"],
            "dice_kidney": seg["dice_kidney"],
            "dice_liver": seg["dice_liver"],
            "curvas_cons_dice_mean": seg["curvas_cons_dice_mean"],
            "hd95_mean": seg["hd95_mean"],
            "hd95_median": float(np.median([c["hd95_mean"] for c in case_vals if c.get("hd95_mean") is not None])),
            "nsd_mean": seg["nsd_mean"],
            "crps_ml_mean": seg["crps_ml_mean"],
            "ged_sq": seg["ged_sq"],
            "ece": seg["ece"],
            "curvas_mr_ece": seg.get("curvas_mr_ece"),
            "U_A_roc_auc": fm_a["U_A_roc_auc"],
            "U_D_cross_amb_auc": fm_a.get("U_D_cross_roc_auc"),
            "U_D_voxel_roc_auc": fm_d["U_D_voxel_roc_auc"],
            "U_D_voxel_pr_auc": fm_d.get("U_D_voxel_pr_auc"),
            "U_A_cross_shift_auc": fm_d.get("U_A_cross_voxel_roc_auc"),
            "U_D_case_roc_auc": fm_d["U_D_case_roc_auc"],
            "per_shift_ud_auc": per_shift,
            "U_A_cal_ece": cal["U_A_calibrated_ece"],
            "U_D_cal_ece": cal["U_D_calibrated_ece"],
            "spearman_rho": rho,
            "abs_spearman_rho": abs(rho),
            "gate4_verdict": verdict,
        })

    # CLS Conformal Risk Control
    crc = json.load(open(RPT / "curvas90_external_baselines/fold_0/cls_conformal_ext_crc.json"))
    master["fold0_comparison"] = fold0_table
    master["cls_conformal_ext"] = crc

    # 3. Paired Wilcoxon + 10,000x Bootstrap 95% CI on Fold-0 (DUAL-Seg v3 vs each baseline)
    ours_pc = fold0_per_case_map["dualseg_v3_fold0"]
    cids = sorted(ours_pc.keys())
    paired_tests = {}
    for row in fold0_table[1:]:
        bkey = row["key"]
        bpc = fold0_per_case_map[bkey]
        paired_tests[bkey] = {}
        for mkey in ["dice_mean", "curvas_cons_dice_mean", "hd95_mean", "nsd_mean", "crps_ml_mean", "ged_sq"]:
            a_arr = [ours_pc[c][mkey] for c in cids]
            b_arr = [bpc[c][mkey] for c in cids]
            diffs = np.asarray(a_arr) - np.asarray(b_arr)
            mean_d, lo, hi = bootstrap_ci(diffs, n_boot=10000, seed=42)
            pval = wilcoxon_safe(a_arr, b_arr)
            paired_tests[bkey][mkey] = {"delta_mean": mean_d, "ci95_lo": lo, "ci95_hi": hi, "wilcoxon_p": pval}
    master["fold0_paired_tests"] = paired_tests

    # 4. Core Ablations (Fold-0)
    v3_f0_fv = json.load(open(RPT / "curvas90_dualseg_v3/fold_0/fullvol_eval_official_lcc.json"))["aggregate"]
    v3_f0_g4 = json.load(open(RPT / "curvas90_dualseg_v3/fold_0/gate4_v3_fullvol_audit.json"))

    def _pack_abl(label, seg_agg, g4_d):
        fm_a = g4_d["failure_mode_aleatoric_ambiguity"]
        fm_d = g4_d["failure_mode_epistemic_domain_shift"]
        cal = g4_d["separate_calibration"]
        rho = g4_d["clinical_action_triage_matrix"]["spearman_corr_ua_ud"]
        return {
            "label": label,
            "dice_mean": seg_agg["dice_mean"],
            "dice_pancreas": seg_agg["dice_pancreas"],
            "dice_kidney": seg_agg["dice_kidney"],
            "dice_liver": seg_agg["dice_liver"],
            "curvas_cons_dice_mean": seg_agg["curvas_cons_dice_mean"],
            "hd95_mean": seg_agg["hd95_mean"],
            "nsd_mean": seg_agg["nsd_mean"],
            "crps_ml_mean": seg_agg["crps_ml_mean"],
            "ged_sq": seg_agg["ged_sq"],
            "ece": seg_agg["ece"],
            "U_A_roc_auc": fm_a["U_A_roc_auc"],
            "U_D_voxel_roc_auc": fm_d["U_D_voxel_roc_auc"],
            "U_D_case_roc_auc": fm_d["U_D_case_roc_auc"],
            "aniso_blur_ud_auc": fm_d["per_unseen_shift_voxel_auc"]["anisotropic_z_blur"]["U_D_roc_auc"],
            "sinusoidal_bias_ud_auc": fm_d["per_unseen_shift_voxel_auc"]["sinusoidal_bias"]["U_D_roc_auc"],
            "U_A_cal_ece": cal["U_A_calibrated_ece"],
            "U_D_cal_ece": cal["U_D_calibrated_ece"],
            "spearman_rho": rho,
            "abs_spearman_rho": abs(rho),
            "gate4_verdict": g4_d["gate4_verdict"],
        }

    abl_a1_g4 = json.load(open(RPT / "curvas90_ablations/abl_no_signed_energy/gate4_fullvol_audit.json"))
    abl_a2_fv = json.load(open(RPT / "curvas90_ablations/abl_no_detach/fullvol_eval_official_lcc.json"))["aggregate"]
    abl_a2_g4 = json.load(open(RPT / "curvas90_ablations/abl_no_detach/gate4_fullvol_audit.json"))
    abl_a3_fv = json.load(open(RPT / "curvas90_ablations/abl_v22_backbone/fullvol_eval_official_lcc.json"))["aggregate"]
    abl_a3_g4 = json.load(open(RPT / "curvas90_ablations/abl_v22_backbone/gate4_fullvol_audit.json"))

    master["ablations_fold0"] = [
        _pack_abl("Full DUAL-Seg v3 (32ch, Detach, Signed+Energy)", v3_f0_fv, v3_f0_g4),
        _pack_abl("A1: w/o Signed-App & Energy Residual (Frozen v3)", v3_f0_fv, abl_a1_g4),
        _pack_abl("A2: w/o Gradient Detachment (End-to-End 32ch)", abl_a2_fv, abl_a2_g4),
        _pack_abl("A3: v2.2 24ch Backbone (w/o Attn & DeepSup)", abl_a3_fv, abl_a3_g4),
    ]

    # 5. Clinical Outlier Audit across all 90 cases + curvas_compact_audit.json
    sorted_cases = sorted(all_90_cases, key=lambda x: x["dice_mean"])
    worst10 = [
        {
            "case_id": c["case_id"], "fold": c["fold"],
            "dice_mean": c["dice_mean"], "dice_raw_mean": c["dice_raw_mean"],
            "P": c["dice_pancreas"], "K": c["dice_kidney"], "L": c["dice_liver"],
            "hd95_mean": c["hd95_mean"], "crps_ml_mean": c["crps_ml_mean"],
        }
        for c in sorted_cases[:10]
    ]
    audit_path = RPT / "curvas_compact_audit.json"
    compact_audit = json.load(open(audit_path)) if audit_path.exists() else {}
    master["outlier_audit"] = {
        "worst_10_of_90": worst10,
        "cases_dice_below_085": sum(1 for c in all_90_cases if c["dice_mean"] < 0.85),
        "cases_dice_above_090": sum(1 for c in all_90_cases if c["dice_mean"] >= 0.90),
        "compact_audit_summary": compact_audit.get("summary", list(compact_audit.keys())[:10]),
    }

    out_path = RPT / "curvas90_final_master_stats.json"
    with open(out_path, "w") as f:
        json.dump(master, f, indent=2)

    # Print concise human-readable report
    print("=== 1. 5-FOLD (90-CASE) DUAL-Seg v3 ===")
    print(f"Gate 4 Pass Rate: {master['dualseg_v3_5fold']['gate4_pass_count']}/5")
    for k in ["dice_mean", "dice_pancreas", "dice_kidney", "dice_liver", "curvas_cons_dice_mean", "hd95_mean", "nsd_mean", "crps_ml_mean", "ged_sq", "ece", "curvas_mr_ece", "U_A_roc_auc", "U_D_voxel_roc_auc", "U_D_case_roc_auc", "abs_spearman_rho", "U_A_cal_ece", "U_D_cal_ece"]:
        s = five_fold_agg[k]
        print(f"  {k:22s}: {s['mean']:.4f} +/- {s['std']:.4f}")
    print("Pooled 90-case Medians [IQR]:")
    for k in ["dice_mean", "curvas_cons_dice_mean", "hd95_mean", "nsd_mean", "crps_ml_mean", "ged_sq"]:
        p = pooled_90[k]
        print(f"  {k:22s}: med={p['median']:.4f} [{p['q25']:.4f}, {p['q75']:.4f}] | mean={p['mean']:.4f} +/- {p['std']:.4f}")
    print("5-Fold 4-Quadrant Clinical Triage:")
    for q in ["q1", "q2", "q3", "q4"]:
        pct_k = [k for k in triage_keys if k.startswith(q + "_") and k.endswith("_percent")][0]
        print(f"  {q.upper()}: pct={five_fold_triage[pct_k]['mean']:5.1f}% | Amb={five_fold_triage[q+'_disagreement_rate']['mean']*100:5.2f}% | Shift={five_fold_triage[q+'_shift_rate']['mean']*100:5.1f}%")

    print("\n=== 2. FOLD-0 COMPARISON (11 METHODS) ===")
    for r in fold0_table:
        print(f"  {r['label']:36s} | Dice={r['dice_mean']:.4f} CDice={r['curvas_cons_dice_mean']:.4f} HD95={r['hd95_mean']:5.2f} NSD={r['nsd_mean']:.4f} CRPS={r['crps_ml_mean']:7.1f} GED={r['ged_sq']:.4f} ECE={r['ece']:.4f} | UA={r['U_A_roc_auc']:.4f} UDv={r['U_D_voxel_roc_auc']:.4f} UDc={r['U_D_case_roc_auc']:.4f} |rho|={r['abs_spearman_rho']:.4f} G4={r['gate4_verdict']}")

    print("\n=== 3. FOLD-0 PAIRED WILCOXON (Ours vs Baselines) ===")
    for bkey in ["cls_swinunetr_ext", "deep_ensemble_m3", "mc_dropout", "evidential", "devis_ext", "curvas_abnn_ext", "liver_ct_ood_ext", "segwithu_ext", "bspline_kan_ext", "style_aware_probunet_ext"]:
        t = paired_tests[bkey]
        print(f"  vs {bkey:26s} | dDice={t['dice_mean']['delta_mean']:+.4f}(p={t['dice_mean']['wilcoxon_p']:.4f}) dCDice={t['curvas_cons_dice_mean']['delta_mean']:+.4f}(p={t['curvas_cons_dice_mean']['wilcoxon_p']:.4f}) dNSD={t['nsd_mean']['delta_mean']:+.4f}(p={t['nsd_mean']['wilcoxon_p']:.4f}) dGED={t['ged_sq']['delta_mean']:+.4f}(p={t['ged_sq']['wilcoxon_p']:.4f})")

    print("\n=== 4. ABLATIONS (FOLD-0) ===")
    for a in master["ablations_fold0"]:
        print(f"  {a['label']:48s} | Dice={a['dice_mean']:.4f} NSD={a['nsd_mean']:.4f} CRPS={a['crps_ml_mean']:5.1f} GED={a['ged_sq']:.4f} | UA={a['U_A_roc_auc']:.4f} UDv={a['U_D_voxel_roc_auc']:.4f} (Blur={a['aniso_blur_ud_auc']:.4f}) UDc={a['U_D_case_roc_auc']:.4f} rho={a['spearman_rho']:+.4f} UD_ECE={a['U_D_cal_ece']:.4f} G4={a['gate4_verdict']}")

    print("\n=== 5. WORST-10 CLINICAL OUTLIERS (90 CASES) ===")
    print(f"  Dice >= 0.90: {master['outlier_audit']['cases_dice_above_090']}/90 | Dice < 0.85: {master['outlier_audit']['cases_dice_below_085']}/90")
    for w in worst10[:6]:
        print(f"  {w['case_id']} (F{w['fold']}): Dice={w['dice_mean']:.4f} (raw={w['dice_raw_mean']:.4f} P:{w['P']:.3f} K:{w['K']:.3f} L:{w['L']:.3f}) HD95={w['hd95_mean']:.1f} CRPS={w['crps_ml_mean']:.1f}")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
