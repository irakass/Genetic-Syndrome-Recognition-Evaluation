#!/usr/bin/env bash
# ViLT + Qwen (SFT + linear probe) on GestaltMML_Training.ipynb split (378 test).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ENV_NAME="${ENV_NAME:-gestalt_mml_env}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
mkdir -p "$LOG_DIR"

TRAIN_CSV="data/train_notebook.csv"
TEST_CSV="data/test_notebook.csv"

# shellcheck source=/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

export UNSLOTH_DISABLE_STATISTICS=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "=== 0/5 prepare_splits_notebook ==="
python prepare_splits_notebook.py

echo "=== 1/5 ViLT (notebook split + notebook aug) ==="
python train_vilt.py \
  --train-csv "$TRAIN_CSV" \
  --test-csv "$TEST_CSV" \
  --augment notebook \
  --out-dir checkpoints/vilt_notebook \
  --metrics-path results/vilt_notebook_metrics.json \
  2>&1 | tee "$LOG_DIR/vilt_notebook_train.log"

echo "=== 2/5 Qwen LoRA SFT ==="
python train.py \
  --train-csv "$TRAIN_CSV" \
  --checkpoint-dir checkpoints/qwen35_lora_notebook \
  2>&1 | tee "$LOG_DIR/qwen_notebook_train.log"

echo "=== 3/5 Qwen SFT eval ==="
python evaluate.py \
  --test-csv "$TEST_CSV" \
  --adapter-dir checkpoints/qwen35_lora_notebook \
  --metrics-path results/metrics_notebook.json \
  --predictions-path results/predictions_notebook.csv \
  2>&1 | tee "$LOG_DIR/qwen_notebook_eval.log"

echo "=== 4/5 Qwen linear probe ==="
python linear_probe.py \
  --train-csv "$TRAIN_CSV" \
  --test-csv "$TEST_CSV" \
  --adapter-dir checkpoints/qwen35_lora_notebook \
  --force-embed \
  --metrics-path results/linear_probe_metrics_lora_notebook.json \
  --predictions-path results/linear_probe_predictions_lora_notebook.csv \
  --cache-dir results/linear_probe_cache_notebook/lora \
  --checkpoint-dir checkpoints/linear_probe_lora_notebook.joblib \
  2>&1 | tee "$LOG_DIR/qwen_notebook_linear_probe.log"

echo "=== 5/5 summary ==="
python - <<'PY'
import json
from pathlib import Path

root = Path("results")
files = {
    "vilt": root / "vilt_notebook_metrics.json",
    "qwen_sft": root / "metrics_notebook.json",
    "qwen_linear_probe": root / "linear_probe_metrics_lora_notebook.json",
}
summary = {"split": "GestaltMML_Training.ipynb", "train_csv": "data/train_notebook.csv", "test_csv": "data/test_notebook.csv"}
for name, path in files.items():
    if path.is_file():
        summary[name] = json.loads(path.read_text(encoding="utf-8"))
out = root / "notebook_split_metrics_summary.json"
out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(f"Wrote {out}")
PY

echo "Done. Logs in $LOG_DIR"
