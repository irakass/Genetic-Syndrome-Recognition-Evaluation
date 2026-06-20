#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gestalt_matcher_env

LAST="saved_models/s2_buffalo_l_w600k_r50_512d_gmdb__v1.1.0_bs64_size112_channels3_last_model.pth"
LOG="validate_buffalo_s2.log"

echo "[$(date)] Waiting for buffalo_l s2 training to finish ($LAST)..." | tee "$LOG"
while pgrep -f "python train_gm_buffalo_l.py --session 2" >/dev/null; do
  sleep 120
done

if [[ ! -f "$LAST" ]]; then
  echo "[$(date)] ERROR: training stopped but $LAST not found" | tee -a "$LOG"
  exit 1
fi

echo "[$(date)] Training done. Running retrieval validation..." | tee -a "$LOG"
python validate_all_models_same_split.py \
  --model_name_contains s2_buffalo_l \
  --merge_existing_csv \
  --reuse_existing_encodings \
  --device cuda \
  2>&1 | tee -a "$LOG"

echo "[$(date)] Done. Rows in all_models_retrieval_summary.csv:" | tee -a "$LOG"
grep s2_buffalo_l all_models_retrieval_summary.csv | tee -a "$LOG" || true
