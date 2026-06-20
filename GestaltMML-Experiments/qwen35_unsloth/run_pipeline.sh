#!/usr/bin/env bash
# Full pipeline: prepare data -> train LoRA -> evaluate (smoke or full).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ENV_NAME="${ENV_NAME:-gestalt_mml_env}"
SMOKE="${SMOKE:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-64}"

# shellcheck source=/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo "=== 1/3 prepare_splits ==="
if [[ "${SMOKE}" == "1" ]]; then
  python prepare_splits.py --max-samples "${MAX_SAMPLES}"
else
  python prepare_splits.py
fi

echo "=== 2/3 train ==="
if [[ "${SMOKE}" == "1" ]]; then
  python train.py --smoke-test
else
  python train.py
fi

echo "=== 3/3 evaluate ==="
if [[ "${SMOKE}" == "1" ]]; then
  python evaluate.py --smoke-test
else
  python evaluate.py
fi

echo "Done. See qwen35_unsloth/results/metrics.json"
