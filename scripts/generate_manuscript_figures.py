#!/usr/bin/env python3
"""
Generate publication-grade 300-DPI vector (PDF) + PNG figures strictly from verified
CURVAS-90 reports from benchmark summary JSON.
"""
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[1]
RPT = ROOT / "results"
EN_FIG = ROOT / "results/figures"
ZH_FIG = ROOT / "results/figures"
EN_FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_both(fig, stem):
    for ext in ("pdf", "png"):
        out_en = EN_FIG / f"{stem}.{ext}"
        fig.savefig(out_en, bbox_inches="tight", dpi=300)
        shutil.copy2(out_en, ZH_FIG / f"{stem}.{ext}")
    plt.close(fig)


def make_fig_ood_5shift(master):
    shifts = [
        ("rician_noise", "Rician\nNoise"),
        ("localized_artifact", "Localized\nArtifact"),
        ("severe_contrast_noise", "Contrast +\nNoise"),
        ("anisotropic_z_blur", "Aniso.\nZ-Blur"),
        ("sinusoidal_bias", "Sinusoidal\nBias"),
        ("overall", "Pooled\n5-Shift"),
    ]
    f0_map = {r["key"]: r for r in master["fold0_comparison"]}
    methods = [
        ("dualseg_v3_fold0", "DUAL-Seg v3 (Ours)", "#0F4C81"),
        ("curvas_abnn_ext", "CURVAS ABNN", "#2E7D32"),
        ("deep_ensemble_m3", "Deep Ensemble (M=3)", "#FB8C00"),
        ("bspline_kan_ext", "B-spline KAN", "#8E24AA"),
        ("devis_ext", "DEviS", "#D81B60"),
        ("segwithu_ext", "SegWithU", "#00897B"),
        ("cls_swinunetr_ext", "CLS SwinUNETR", "#6D4C41"),
    ]

    fig, ax = plt.subplots(figsize=(9.4, 3.75))
    x = np.arange(len(shifts))
    n_m = len(methods)
    width = 0.80 / n_m

    for idx, (mkey, mlabel, color) in enumerate(methods):
        row = f0_map[mkey]
        vals = [row["U_D_voxel_roc_auc"] if sk == "overall" else row["per_shift_ud_auc"][sk] for sk, _ in shifts]
        offset = (idx - (n_m - 1) / 2.0) * width
        bars = ax.bar(
            x + offset, vals, width=width * 0.92, color=color, alpha=0.94 if idx == 0 else 0.80,
            edgecolor="black" if idx == 0 else "none", linewidth=0.6 if idx == 0 else 0.0,
            label=mlabel,
        )
        if idx == 0:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#0F4C81")

    ax.axhline(0.50, color="#555555", linestyle=":", linewidth=0.9, label="Chance level (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in shifts])
    ax.set_ylabel("Voxel-Level Domain-Shift ROC-AUC")
    ax.set_ylim(0.35, 1.08)
    ax.set_title("Unseen Domain-Shift Detection Across Five Held-Out Perturbation Families (CURVAS-90 Fold-0)", pad=26)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.2)
    save_both(fig, "fig_ood_5shift_comparison")


def make_fig_5fold_and_disentanglement(master):
    # Collect all 90 cases directly from fold JSONs
    all_cases = []
    for f in range(5):
        fv = json.load(open(RPT / f"curvas90_dualseg_v3/fold_{f}/fullvol_eval_official_lcc.json"))
        for c in fv["per_case"]:
            all_cases.append({"fold": f, **c})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): 90-Case 5-Fold Segmentation Distribution
    metric_specs = [
        ("dice_pancreas", "Pancreas\nDice", "#E65100"),
        ("dice_kidney", "Kidney\nDice", "#2E7D32"),
        ("dice_liver", "Liver\nDice", "#1565C0"),
        ("dice_mean", "Mean\nDice", "#0F4C81"),
        ("curvas_cons_dice_mean", "CURVAS\nCDice", "#6A1B9A"),
        ("nsd_mean", "NSD\n@2mm", "#00695C"),
    ]
    data_cols = [[c[k] for c in all_cases] for k, _, _ in metric_specs]
    positions = np.arange(1, len(metric_specs) + 1)

    bp = ax1.boxplot(
        data_cols, positions=positions, widths=0.48, patch_artist=True, showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.6},
        whiskerprops={"linewidth": 1.0, "color": "#444444"},
        capprops={"linewidth": 1.0, "color": "#444444"},
    )
    rng = np.random.default_rng(7)
    for patch, col_vals, pos, (_, _, color) in zip(bp["boxes"], data_cols, positions, metric_specs):
        patch.set_facecolor(color)
        patch.set_alpha(0.30)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.1)
        jitter = rng.normal(0, 0.075, size=len(col_vals))
        ax1.scatter(pos + jitter, col_vals, s=9, alpha=0.55, color=color, edgecolors="none", zorder=3)
        med = float(np.median(col_vals))
        ax1.text(pos, 1.01, f"{med:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=color)

    ax1.axhline(0.90, color="#777777", linestyle="--", linewidth=0.8)
    ax1.annotate("UKCHLL101\n(0.434)", xy=(4, 0.4336), xytext=(4.35, 0.44), fontsize=6.6, color="#B71C1C",
                 arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#B71C1C"})
    ax1.annotate("UKCHLL112\n(0.676)", xy=(4, 0.6761), xytext=(4.35, 0.64), fontsize=6.6, color="#B71C1C",
                 arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#B71C1C"})
    ax1.set_xticks(positions)
    ax1.set_xticklabels([m[1] for m in metric_specs])
    ax1.set_ylabel("Score (90 Held-Out CT Volumes)")
    ax1.set_ylim(0.36, 1.075)
    ax1.set_title("(a) 5-Fold (90-Case) Segmentation & Surface Accuracy\n(Medians shown above; 73/90 cases Dice ≥ 0.90)")

    # Panel (b): Uncertainty Disentanglement Landscape (UA AUC vs UD Voxel AUC, bubble = 1 - |rho|)
    rect = patches.FancyBboxPatch(
        (0.75, 0.75), 0.23, 0.20, boxstyle="round,pad=0.008",
        linewidth=1.1, edgecolor="#2E7D32", facecolor="#E8F5E9", alpha=0.75, zorder=1
    )
    ax2.add_patch(rect)
    ax2.text(0.865, 0.946, "Gate 4 PASS Zone\n(High $U_A$, High $U_D$, Low $|\\rho|$)", ha="center", va="top", fontsize=6.9, color="#1B5E20", fontweight="bold")

    # Plot external baselines with non-overlapping callouts
    short_names = {
        "cls_swinunetr_ext": ("CLS SwinUNETR", (-18, -26)),
        "deep_ensemble_m3": ("Deep Ensemble", (14, 14)),
        "mc_dropout": ("MC Dropout", (16, 1)),
        "evidential": ("Evidential", (-40, -14)),
        "devis_ext": ("DEviS", (18, -14)),
        "curvas_abnn_ext": ("ABNN", (18, 28)),
        "liver_ct_ood_ext": ("LiverCT-OOD", (20, -24)),
        "segwithu_ext": ("SegWithU", (12, 8)),
        "bspline_kan_ext": ("B-spline KAN", (-66, 20)),
        "style_aware_probunet_ext": ("Style-Aware", (-68, 5)),
    }
    for row in master["fold0_comparison"][1:]:
        k = row["key"]
        ua = row["U_A_roc_auc"]
        ud = row["U_D_voxel_roc_auc"]
        orth = max(0.05, 1.0 - row["abs_spearman_rho"])
        ax2.scatter(ua, ud, s=30 + 170 * orth, color="#B0BEC5", edgecolors="#455A64", linewidth=0.9, alpha=0.9, zorder=3)
        lbl, (dx, dy) = short_names[k]
        ax2.annotate(
            lbl, xy=(ua, ud), xytext=(dx, dy), textcoords="offset points", fontsize=6.4, color="#37474F",
            arrowprops={"arrowstyle": "-", "lw": 0.55, "color": "#78909C"},
        )

    # Plot all 5 folds of DUAL-Seg v3
    fold_offsets = {0: (-22, -13), 1: (11, 5), 2: (-28, 3), 3: (9, -12), 4: (11, -3)}
    for pf in master["dualseg_v3_5fold"]["per_fold"]:
        orth = 1.0 - pf["abs_spearman_rho"]
        ax2.scatter(
            pf["U_A_roc_auc"], pf["U_D_voxel_roc_auc"], s=30 + 170 * orth,
            color="#1E88E5", edgecolors="#0D2B45", linewidth=0.9, alpha=0.88, zorder=4
        )
        dx, dy = fold_offsets[pf["fold"]]
        ax2.annotate(f"F{pf['fold']}", xy=(pf["U_A_roc_auc"], pf["U_D_voxel_roc_auc"]),
                     xytext=(dx, dy), textcoords="offset points", fontsize=6.8, fontweight="bold", color="#0F4C81")

    # 5-fold mean star
    ua5 = master["dualseg_v3_5fold"]["fold_mean_std"]["U_A_roc_auc"]["mean"]
    ud5 = master["dualseg_v3_5fold"]["fold_mean_std"]["U_D_voxel_roc_auc"]["mean"]
    ax2.scatter([ua5], [ud5], marker="*", s=240, color="#D32F2F", edgecolors="#111111", linewidth=0.7, zorder=5,
                label="DUAL-Seg v3 (5-Fold Mean, 5/5 PASS)")
    ax2.scatter([], [], s=140, color="#1E88E5", edgecolors="#0D2B45", label="DUAL-Seg v3 Folds 0–4 (size ∝ 1−|ρ|)")
    ax2.scatter([], [], s=80, color="#B0BEC5", edgecolors="#455A64", label="10 External Baselines (0/10 PASS)")

    ax2.set_xlabel("Aleatoric Ambiguity $U_A$ ROC-AUC")
    ax2.set_ylabel("Epistemic Domain-Shift $U_D$ Voxel ROC-AUC")
    ax2.set_xlim(0.49, 0.99)
    ax2.set_ylim(0.45, 0.97)
    ax2.set_title("(b) Dual-Source Disentanglement Landscape\n(All 5 DUAL-Seg v3 Folds vs. 10 Fold-0 Baselines)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.7)

    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig_5fold_and_disentanglement")


def make_fig_triage_and_ablations(master):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel (a): 5-Fold 4-Quadrant Clinical Triage Matrix
    tri = master["dualseg_v3_5fold"]["triage_5fold"]
    quads = ["Q1\nRoutine\nPass", "Q2\nBoundary\nReview", "Q3\nDomain\nEscalate", "Q4\nFull\nAbstain"]
    amb_m = [tri[f"q{i}_disagreement_rate"]["mean"] * 100 for i in range(1, 5)]
    amb_s = [tri[f"q{i}_disagreement_rate"]["std"] * 100 for i in range(1, 5)]
    sh_m = [tri[f"q{i}_shift_rate"]["mean"] * 100 for i in range(1, 5)]
    sh_s = [tri[f"q{i}_shift_rate"]["std"] * 100 for i in range(1, 5)]

    x = np.arange(4)
    w = 0.36
    b1 = ax1.bar(x - w / 2, amb_m, width=w, yerr=amb_s, capsize=2.5, color="#FB8C00", edgecolor="#7F3F00", linewidth=0.7,
                 label="Inter-Rater Disagreement Rate (%)")
    b2 = ax1.bar(x + w / 2, sh_m, width=w, yerr=sh_s, capsize=2.5, color="#1565C0", edgecolor="#0A2E5C", linewidth=0.7,
                 label="Unseen Domain-Shift Rate (%)")

    for bars, vals, errs in ((b1, amb_m, amb_s), (b2, sh_m, sh_s)):
        for bar, val, err in zip(bars, vals, errs):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, val + err + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(quads)
    ax1.set_ylabel("Empirical Voxel Event Rate (%)")
    ax1.set_ylim(0, 102)
    ax1.set_title("(a) 5-Fold 4-Quadrant Clinical Triage Matrix\n(Double Dissociation of Boundary vs. Shift Failure)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Panel (b): Core Ablations (Fold-0)
    abls = master["ablations_fold0"]
    labels = ["Full\nDUAL-Seg v3", "A1: w/o\nSigned+Energy", "A2: w/o\nGrad. Detach", "A3: v2.2\n24ch Backbone"]
    metrics = [
        ("dice_mean", "Mean Dice", "#0F4C81"),
        ("U_D_voxel_roc_auc", "$U_D$ Voxel AUC", "#2E7D32"),
        ("aniso_blur_ud_auc", "Aniso. Z-Blur AUC", "#6A1B9A"),
    ]
    x2 = np.arange(len(abls))
    w2 = 0.25
    for idx, (mk, ml, col) in enumerate(metrics):
        vals = [a[mk] for a in abls]
        off = (idx - 1) * w2
        bars = ax2.bar(x2 + off, vals, width=w2 * 0.92, color=col, alpha=0.88, edgecolor="#222222", linewidth=0.5, label=ml)
        for bar, val in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col)

    # Annotate U_D ECE underneath top axis
    for i, a in enumerate(abls):
        ax2.text(i, 0.365, f"$U_D$ ECE: {a['U_D_cal_ece']:.3f}", ha="center", va="bottom", fontsize=6.6,
                 bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FFF8E1", "edgecolor": "#FFB300", "lw": 0.6})

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Metric Value (Fold-0 Full-Volume)")
    ax2.set_ylim(0.34, 1.06)
    ax2.set_title("(b) Controlled Component Ablation Study (Fold-0)\n(Mechanism Validation & Detach Trade-Off)")
    ax2.legend(ncol=3, loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.9)

    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig_triage_and_ablations")


def main():
    master = json.load(open(RPT / "curvas90_final_master_stats.json"))
    make_fig_ood_5shift(master)
    make_fig_5fold_and_disentanglement(master)
    make_fig_triage_and_ablations(master)
    print("Generated 3 publication figures (PDF + PNG) into:")
    print(" ", EN_FIG)
    print(" ", ZH_FIG)
    for f in sorted(EN_FIG.iterdir()):
        print("  ", f.name, f.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
