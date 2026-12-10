# DUAL-Seg

**Single-Pass Disentanglement of Annotation Ambiguity and Domain Shift for Clinically Calibrated Multi-Organ CT Segmentation**

<p align="center">
  <img src="assets/fig_dualseg_architecture.png" alt="DUAL-Seg Architecture" width="100%"/>
</p>

## Overview

**DUAL-Seg** is a single-forward-pass 3D multi-organ abdominal CT segmentation framework that explicitly separates two orthogonal sources of predictive uncertainty:

- **Annotation Ambiguity ($U_A$)**: intrinsic inter-expert boundary disagreement supervised directly from multi-rater Shannon entropy across clean and domain-perturbed views.
- **Domain-Shift Uncertainty ($U_D$)**: distributional acquisition-shift and covariate-shift risk (scanner noise, contrast drift, bias fields, axial blur, and localized artifacts) relative to the clean training manifold, captured via a parameter-free 10-channel pre-InstanceNorm directional appearance descriptor (`AppearanceDescriptor3D`), clean-only stationary EMA feature deviations (`RunningFeatureStats`), and strictly positive-slope monotonic Mahalanobis-energy residual skips.

All uncertainty heads are isolated from the segmentation backbone via explicit stop-gradient barriers (`sg`) across the full 180-epoch training schedule (`2.49%` parameter overhead, zero Dice degradation; with an optional 30-epoch frozen-backbone Stage-2 retrofit for pre-certified external backbones), followed by independent patient-level Platt/temperature scaling into a four-quadrant clinical triage protocol (**Q1–Q4**).

## Key Results (90-Case Multi-Rater CURVAS Cohort, Leak-Free 2.0 mm Full-Volume Evaluation)

| Evaluation Scope | Consensus Dice | CDice | NSD (2.0 mm) | HD95 (mm) | CRPS (mL) | GED² | Seg ECE | $U_A$ AUC | $U_D$ Vox / Case AUC | $\|\rho(U_A, U_D)\|$ | Gate 4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Mean ± SD** | **0.9166 ± 0.0207** | **0.9316 ± 0.0353** | **0.9140 ± 0.0269** | 7.73 ± 4.16 | **35.08 ± 20.02** | **0.2405 ± 0.0525** | **0.0008 ± 0.0004** | **0.8951 ± 0.0437** | **0.8827 / 0.9614** | **0.0581 ± 0.0305** | **5/5 PASS** |
| **90-Case Pooled Median** | **0.9432** | **0.9655** | **0.9447** | **2.55** | **11.60** | **0.1755** | — | — | — | — | — |

- **Model footprint & throughput**: `6.92 M` parameters (`0.17 M` / `2.49%` uncertainty heads), single deterministic forward pass (`11.2 s` per full 2.0 mm abdominal CT volume on a single RTX 2080 Ti).
- **Double dissociation across four triage quadrants (5-fold)**: Q1 → Q2 raises inter-rater disagreement `8.8x` (`1.33% -> 11.74%`) at flat unseen-shift rate (`16.8% -> 16.3%`); Q1 → Q3 raises unseen-shift incidence `4.1x` (`16.8% -> 68.7%`) while keeping disagreement near floor (`1.39%`); Q4 isolates concurrent boundary and shift risk (`11.84%` disagreement, `83.8%` shift).

## Repository Structure

```text
.
├── assets/
│   └── fig_dualseg_architecture.png       # Overall framework overview
├── configs/
│   ├── curvas90_5fold_splits.json         # Deterministic stratified 5-fold split (72/18, seed=42)
│   ├── curvas90_dualseg_v3/               # Fold 0–4 DUAL-Seg v3 YAML configs
│   └── curvas90_ablations/                # Controlled ablation configs (A1, A2, A3)
├── results/
│   └── curvas90_final_master_stats.json   # Verified aggregate metrics and paired test statistics
├── scripts/
│   ├── run_5fold_dualseg_v3.sh            # End-to-end 5-fold training, evaluation, and Gate-4 audit
│   ├── analyze_final_curvas90_stats.py    # Paired Wilcoxon + bootstrap summary generator
│   └── generate_manuscript_figures.py     # Benchmark figure reproduction script
├── src/
│   ├── models/
│   │   ├── dual_seg.py                    # DUAL-Seg v3 backbone, BottleneckTransformer3D, U_A & U_D heads
│   │   └── baselines.py                   # Deep Ensemble, MC Dropout, Evidential Dirichlet baselines
│   ├── losses/
│   │   └── disentangled_loss.py           # Multi-rater SoftCE+SoftDice, domain-invariant U_A, boundary-invariant U_D
│   ├── datasets/
│   │   └── curvas_dataset.py              # Multi-rater 3D patch and full-volume dataset loaders
│   ├── metrics/
│   │   └── evaluation.py                  # Dice, MR-Dice, CDice, HD95, NSD, analytical CRPS, GED^2, ECE, LCC
│   ├── calibration/
│   │   ├── gate4_evaluation.py            # Five unseen shifts, patient-split Platt scaling, Gate-4 triage audit
│   │   ├── nested_patient_calibration_audit.py # Full 90-patient nested cross-fitting, Brier/NLL & cluster bootstrap CI
│   │   └── eval_baselines_fullvol.py      # Unified full-volume + Gate-4 evaluator for comparison models
│   ├── utils/
│   │   ├── preprocess_compact_fullvol.py  # Leak-free HU>-500 body-mask crop, 2.0 mm resampling, uint8 bit-packing
│   │   ├── sliding_window.py              # 3D Gaussian-weighted sliding-window inference
│   │   ├── profile_inference.py           # CUDA-synchronized peak VRAM & latency profiler
│   │   ├── data_audit.py                  # Cohort multi-rater agreement audit
│   │   ├── audit_curvas_compact.py        # Preprocessed dataset integrity verifier
│   │   └── verify_fullvol_pipeline.py     # Pipeline verification utility
│   ├── train.py                           # Stage-1 gradient-isolated training
│   ├── train_heads_stage2.py              # Stage-2 frozen-backbone EMA lock & uncertainty fine-tuning
│   ├── train_baseline.py                  # Classical baseline trainer
│   ├── evaluate_fullvol.py                # Full-volume 2.0 mm sliding-window + LCC evaluation
│   ├── run_external_baselines.py     # External baseline runner (batch 1/2)
│   └── run_external_baselines_batch3.py        # External baseline runner (batch 3)
└── requirements.txt
```

## Installation

```bash
conda create -n dualseg python=3.12 -y
conda activate dualseg
pip install -r requirements.txt
```

## Dataset Preparation

Download the public 90-case multi-rater CURVAS abdominal CT cohort (Version 3, Zenodo record `13767408`) into `data/curvas/`, then run the strictly leak-free preprocessing pipeline (automatic CT body-mask cropping at `HU > -500` using zero label information, isotropic `2.0 mm` resampling, soft-tissue window `[-125, 275] HU -> [0, 1]`, and lossless 3-rater `uint8` bit-packing):

```bash
PYTHONPATH=. python3 src/utils/preprocess_compact_fullvol.py \
  --data_dir data/curvas \
  --output_dir data/curvas/preprocessed_fullvol_2mm \
  --manifest results/curvas_compact_2mm_manifest.json
```

## Training, Evaluation, and Gate-4 Audit

### Full 5-Fold Reproduction

```bash
bash scripts/run_5fold_dualseg_v3.sh
```

### Single-Fold Step-by-Step (Fold 0 Example)

1. **Stage 1 — Gradient-Isolated Multi-Rater Backbone Training**:
   ```bash
   PYTHONPATH=. python3 src/train.py \
     --config configs/curvas90_dualseg_v3/fold_0.yaml \
     --save_dir checkpoints/curvas90_dualseg_v3/fold_0 \
     --report_dir results/curvas90_dualseg_v3/fold_0
   ```

2. **(Optional) Stage 2 — 30-Epoch Frozen-Backbone Plug-In Retrofit** (when attaching uncertainty heads to a pre-trained external backbone):
   ```bash
   PYTHONPATH=. python3 src/train_heads_stage2.py \
     --config configs/curvas90_dualseg_v3/fold_0.yaml \
     --backbone_ckpt checkpoints/curvas90_dualseg_v3/fold_0/best_model.pth \
     --out_ckpt checkpoints/curvas90_dualseg_v3/fold_0/stage2_best_model.pth \
     --out_report results/curvas90_dualseg_v3/fold_0/stage2_metrics.json \
     --epochs 30 --lr 1.5e-3 --min_save_epoch 15 --use_signed_app
   ```

3. **Full-Volume 2.0 mm Sliding-Window + Anatomical LCC Evaluation** (`--lcc_min_rel_ratio 0.05` default; `0.20` for sensitivity audit):
   ```bash
   PYTHONPATH=. python3 src/evaluate_fullvol.py \
     --ckpt checkpoints/curvas90_dualseg_v3/fold_0/best_model.pth \
     --config configs/curvas90_dualseg_v3/fold_0.yaml \
     --lcc_min_rel_ratio 0.05 \
     --out_json results/curvas90_dualseg_v3/fold_0/fullvol_eval_official_lcc.json
   ```

4. **Gate-4 Five Unseen Shifts, Independent Calibration & Four-Quadrant Triage Audit**:
   ```bash
   PYTHONPATH=. python3 src/calibration/gate4_evaluation.py \
     --dual_ckpt checkpoints/curvas90_dualseg_v3/fold_0/best_model.pth \
     --std_ckpt checkpoints/curvas90_dualseg_v3/fold_0/best_model.pth \
     --config configs/curvas90_dualseg_v3/fold_0.yaml \
     --out_json results/curvas90_dualseg_v3/fold_0/gate4_v3_fullvol_audit.json \
     --fullvol
   ```

### Ablation Configurations

Controlled ablation configs are provided under `configs/curvas90_ablations/`:
- `abl_no_signed_energy.yaml` (**A1**): without signed appearance deviations and Mahalanobis-energy residual skips
- `abl_no_detach.yaml` (**A2**): end-to-end joint training without stop-gradient detachment
- `abl_v22_backbone.yaml` (**A3**): compact 24-channel 3D residual U-Net without bottleneck self-attention and deep supervision

### Synchronized GPU Memory & Latency Profiling

```bash
PYTHONPATH=. python3 src/utils/profile_inference.py \
  --ckpt checkpoints/curvas90_dualseg_v3/fold_0/best_model.pth \
  --config configs/curvas90_dualseg_v3/fold_0.yaml \
  --sw_batch_size 2 --warmup_iters 3 --timed_iters 10 --num_volumes 3
```

### Verified Environment & Determinism

- **Tested stack**: Python `3.12.3`, PyTorch `2.8.0+cu128` (CUDA `12.8`, cuDNN `91002`, AMP FP16), MONAI `1.6.1`, NumPy `2.3.2`, SciPy `1.18.1`, scikit-learn `1.9.1`, nibabel `5.5.0`.
- **Random seeds**: `seed=42` for all 5-fold splits, DUAL-Seg v3 training, and single-seed baselines (`cudnn.deterministic=True`); `seed={42, 43, 44}` for Deep Ensemble ($M=3$); deterministic per-case unseen-shift generator seed `5000 + case_idx * 10 + shift_idx`.
