#!/usr/bin/env bash
set -euo pipefail

# End-to-end 5-fold DUAL-Seg v3 training, frozen-backbone Stage-2 calibration,
# full-volume sliding-window evaluation, and Gate-4 unseen-shift audit.
# Usage: bash scripts/run_5fold_dualseg_v3.sh

export PYTHONPATH="${PYTHONPATH:-.}:."

for FOLD in 0 1 2 3 4; do
  CFG="configs/curvas90_dualseg_v3/fold_${FOLD}.yaml"
  CKPT_DIR="checkpoints/curvas90_dualseg_v3/fold_${FOLD}"
  RES_DIR="results/curvas90_dualseg_v3/fold_${FOLD}"
  mkdir -p "${CKPT_DIR}" "${RES_DIR}"

  echo "=== [Fold ${FOLD}] Stage 1: Gradient-Isolated Backbone Training ==="
  python3 src/train.py \
    --config "${CFG}" \
    --save_dir "${CKPT_DIR}" \
    --report_dir "${RES_DIR}"

  echo "=== [Fold ${FOLD}] Stage 2: Frozen-Backbone Uncertainty Calibration ==="
  python3 src/train_heads_stage2.py \
    --config "${CFG}" \
    --backbone_ckpt "${CKPT_DIR}/best_model.pth" \
    --out_ckpt "${CKPT_DIR}/stage2_best_model.pth" \
    --out_report "${RES_DIR}/stage2_metrics.json" \
    --epochs 30 \
    --lr 1.5e-3 \
    --min_save_epoch 15 \
    --use_signed_app

  echo "=== [Fold ${FOLD}] Full-Volume 2.0mm Sliding-Window + LCC Evaluation ==="
  python3 src/evaluate_fullvol.py \
    --ckpt "${CKPT_DIR}/stage2_best_model.pth" \
    --config "${CFG}" \
    --lcc_min_rel_ratio 0.05 \
    --out_json "${RES_DIR}/fullvol_eval_official_lcc.json"

  echo "=== [Fold ${FOLD}] Gate-4 Unseen-Shift Disentanglement & Triage Audit ==="
  python3 src/calibration/gate4_evaluation.py \
    --dual_ckpt "${CKPT_DIR}/stage2_best_model.pth" \
    --std_ckpt "${CKPT_DIR}/stage2_best_model.pth" \
    --config "${CFG}" \
    --out_json "${RES_DIR}/gate4_v3_fullvol_audit.json" \
    --fullvol
done
