#!/usr/bin/env bash
# Install PyTorch + Unsloth into gestalt_mml_env (after conda env create).
set -euo pipefail

ENV_NAME="${ENV_NAME:-gestalt_mml_env}"
PY="$(conda info --base)/envs/${ENV_NAME}/bin/python"
PIP="$(conda info --base)/envs/${ENV_NAME}/bin/pip"

echo "Using: $PY"

"$PIP" install --upgrade pip
"$PIP" install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"$PIP" install pandas pyyaml tqdm datasets accelerate peft pillow einops scikit-learn joblib

# Unsloth + Qwen3.5 need transformers 5.x; pin trl for unsloth_zoo compatibility
"$PIP" install --upgrade --force-reinstall --no-cache-dir "unsloth==2026.5.8" unsloth_zoo
"$PIP" install "transformers>=5.5" "trl>=0.24"

echo "Done. Test: $PY -c \"import unsloth; print('ok')\""
