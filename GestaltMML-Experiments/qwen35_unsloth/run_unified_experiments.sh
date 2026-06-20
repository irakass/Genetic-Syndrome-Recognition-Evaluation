#!/usr/bin/env bash
# Retrain ViLT + Qwen (SFT + linear probe) on data/train.csv and data/test.csv.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ENV_NAME="${ENV_NAME:-gestalt_mml_env}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
mkdir -p "$LOG_DIR"

# shellcheck source=/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

export UNSLOTH_DISABLE_STATISTICS=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "=== 0/5 prepare_splits (if missing) ==="
if [[ ! -f data/train.csv || ! -f data/test.csv ]]; then
  python prepare_splits.py
fi

echo "=== 1/5 ViLT (unified split) ==="
python train_vilt.py 2>&1 | tee "$LOG_DIR/vilt_train.log"

echo "=== 2/5 Qwen LoRA SFT ==="
python train.py 2>&1 | tee "$LOG_DIR/qwen_train.log"

echo "=== 3/5 Qwen SFT eval ==="
python evaluate.py 2>&1 | tee "$LOG_DIR/qwen_eval.log"

echo "=== 4/5 Qwen linear probe ==="
python linear_probe.py --force-embed 2>&1 | tee "$LOG_DIR/qwen_linear_probe.log"

echo "=== 5/5 summary ==="
python - <<'PY'
import json
from pathlib import Path

root = Path(".")
files = {
    "vilt": root / "results/vilt_metrics.json",
    "qwen_sft": root / "results/metrics.json",
    "qwen_linear_probe": root / "results/linear_probe_metrics_lora.json",
}
summary = {}
for name, path in files.items():
    if path.is_file():
        with path.open() as f:
            summary[name] = json.load(f)
out = root / "results/unified_metrics_summary.json"
with out.open("w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
print(f"Wrote {out}")
PY

echo "Done. Logs in $LOG_DIR"
