#!/usr/bin/env bash
# Start ComfyUI (AMD ROCm)
set -euo pipefail

COMFYUI_DIR="${COMFYUI_DIR:-$HOME/comfyui}"
source "$COMFYUI_DIR/.venv/bin/activate"

python "$COMFYUI_DIR/main.py" \
  --listen 0.0.0.0 \
  --port 8188 \
  "${@}"
