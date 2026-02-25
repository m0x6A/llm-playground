#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server
# Usage: ./start_vllm.sh [model_id] [--extra-flags]
set -euo pipefail

MODEL="${1:-meta-llama/Llama-3.2-3B-Instruct}"
PORT="${VLLM_PORT:-8000}"
shift || true

source "$(dirname "$0")/../.venv/bin/activate"

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --port "$PORT" \
  --dtype float16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  "$@"
