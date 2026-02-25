#!/usr/bin/env bash
# Start Ollama server in the background (suitable for WSL2 without systemd)
export OLLAMA_HOST=0.0.0.0:11434
export OLLAMA_KEEP_ALIVE=30m
# Uncomment to restrict which GPU(s) Ollama uses:
# export ROCR_VISIBLE_DEVICES=0

if pgrep -x ollama &>/dev/null; then
  echo "Ollama already running ($(pgrep -x ollama))."
else
  nohup ollama serve > "$HOME/.ollama/ollama.log" 2>&1 &
  echo "Ollama started (pid $!). Log: ~/.ollama/ollama.log"
fi
