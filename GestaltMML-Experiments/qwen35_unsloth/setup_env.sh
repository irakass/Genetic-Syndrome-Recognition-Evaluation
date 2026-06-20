#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ENV_NAME="${ENV_NAME:-gestalt_mml_env}"

if conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
  echo "Conda env '${ENV_NAME}' already exists. Activate with: conda activate ${ENV_NAME}"
else
  echo "Creating conda env '${ENV_NAME}'..."
  conda env create -f environment.yml -n "${ENV_NAME}"
fi

echo ""
echo "To activate:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "Then install/update Unsloth (recommended by Unsloth docs):"
echo "  pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo"
