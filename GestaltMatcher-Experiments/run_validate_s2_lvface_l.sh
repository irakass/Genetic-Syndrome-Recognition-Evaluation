#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gestalt_matcher_env

LAST="saved_models/s2_lvface_l_glint360k_512d_gmdb__v1.1.0_bs16_size112_channels3_last_model.pth"
LOG="validate_s2_lvface_l.log"

echo "[$(date)] Waiting for training to finish ($LAST)..." | tee "$LOG"
while pgrep -f "python train_gm_lvface.py --session 2" >/dev/null; do
  sleep 120
done

if [[ ! -f "$LAST" ]]; then
  echo "[$(date)] ERROR: training stopped but $LAST not found" | tee -a "$LOG"
  exit 1
fi

echo "[$(date)] Training done. Running retrieval validation..." | tee -a "$LOG"
python validate_all_models_same_split.py \
  --model_name_contains s2_lvface_l \
  --merge_existing_csv \
  2>&1 | tee -a "$LOG"
echo "[$(date)] Validation complete." | tee -a "$LOG"
