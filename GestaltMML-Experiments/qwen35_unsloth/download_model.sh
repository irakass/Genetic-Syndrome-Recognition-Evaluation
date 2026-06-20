#!/usr/bin/env bash
# Pre-download unsloth/Qwen3.5-2B (avoids 120s Unsloth HF timeout during train.py).
set -euo pipefail
ENV_NAME="${ENV_NAME:-gestalt_mml_env}"
HF="$(conda info --base 2>/dev/null)/envs/${ENV_NAME}/bin/hf"
if [[ ! -x "$HF" ]]; then
  HF="$(conda info --base 2>/dev/null)/envs/${ENV_NAME}/bin/huggingface-cli"
fi
echo "Downloading unsloth/Qwen3.5-2B ..."
"$HF" download unsloth/Qwen3.5-2B
echo "Done. Cache: ~/.cache/huggingface/hub/models--unsloth--Qwen3.5-2B"
