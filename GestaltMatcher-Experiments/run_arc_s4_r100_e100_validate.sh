#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gestalt_matcher_env

LOG=train_gm_arc_s4_r100_e100.log
LAST="saved_models/s4_glint360k_r100_512d_gmdb__v1.1.0_bs128_size112_channels3_last_model.pth"
VAL_LOG=validate_arc_s4_r100_e100.log

echo "[$(date)] Starting ArcFace R100 s4 training (100 epochs)..." | tee "$LOG"
PYTHONUNBUFFERED=1 python -u train_gm_arc.py \
  --session 4 \
  --paper_model b \
  --epochs 100 \
  --data_dir ./data \
  --dataset_version v1.1.0 \
  --device cuda \
  --local \
  2>&1 | tee -a "$LOG"

if [[ ! -f "$LAST" ]]; then
  echo "[$(date)] ERROR: training finished but $LAST not found" | tee -a "$LOG"
  exit 1
fi

echo "[$(date)] Training done. Running retrieval validation..." | tee -a "$VAL_LOG"
PYTHONUNBUFFERED=1 python -u validate_all_models_same_split.py \
  --model_name_contains s4_glint360k_r100 \
  --merge_existing_csv \
  --device cuda \
  2>&1 | tee -a "$VAL_LOG"

echo "[$(date)] Done. Rows in all_models_retrieval_summary.csv:" | tee -a "$VAL_LOG"
grep s4_glint360k_r100 all_models_retrieval_summary.csv | tee -a "$VAL_LOG"
