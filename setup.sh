#!/usr/bin/env bash
# =============================================================================
# WSL2 Local AI Development Environment Setup
# AMD GPU (ROCm) + Ollama + vLLM + Python (uv) + Node.js (nvm) + ComfyUI
# =============================================================================
set -euo pipefail

# --- Colors ------------------------------------------------------------------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'
BOLD='\033[1m'; RESET='\033[0m'

info()    { echo -e "${CYAN}[INFO]${RESET}  $*"; }
success() { echo -e "${GREEN}[OK]${RESET}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${RESET}  $*"; }
fatal()   { echo -e "${RED}[FATAL]${RESET} $*" >&2; exit 1; }
header()  { echo -e "\n${BOLD}${CYAN}=== $* ===${RESET}\n"; }

# --- Versions ----------------------------------------------------------------
ROCM_VERSION="6.4"            # ROCm release to install
NVM_VERSION="0.40.3"          # nvm tag
NODE_VERSION="22"             # Node.js LTS major
PYTHON_VERSION="3.12"         # Python version for uv venvs
COMFYUI_DIR="$HOME/comfyui"   # Where ComfyUI will be cloned

# --- Shell RC file -----------------------------------------------------------
# Prefer ~/.zshrc; fall back to ~/.bashrc for non-zsh users.
if [[ "${SHELL:-}" == */zsh ]] || [[ -f "$HOME/.zshrc" ]]; then
  RC_FILE="$HOME/.zshrc"
else
  RC_FILE="$HOME/.bashrc"
fi
info "Shell RC file: $RC_FILE"

# =============================================================================
# 0. Pre-flight checks
# =============================================================================
header "Pre-flight checks"

[[ "$(uname -r)" == *microsoft* || "$(uname -r)" == *WSL* ]] \
  || warn "Kernel doesn't look like WSL2 — continuing anyway."

if ! grep -qi "ubuntu\|debian" /etc/os-release 2>/dev/null; then
  fatal "This script targets Ubuntu/Debian WSL2 distros."
fi

UBUNTU_CODENAME=$(. /etc/os-release && echo "${UBUNTU_CODENAME:-${VERSION_CODENAME}}")
info "Detected Ubuntu codename: ${UBUNTU_CODENAME}"

# Check for AMD GPU exposure inside WSL2
if ls /dev/dri/render* &>/dev/null; then
  success "AMD GPU render node(s) found: $(ls /dev/dri/render*)"
else
  warn "No /dev/dri/render* found. Make sure:"
  warn "  1. Your Windows AMD driver supports WSL GPU passthrough (20H2+)."
  warn "  2. You are running WSL2 (not WSL1)."
  warn "Continuing — ROCm toolchain will still be installed."
fi

# =============================================================================
# 1. System packages
# =============================================================================
header "Updating system packages"

sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends \
  curl wget git git-lfs build-essential ca-certificates gnupg lsb-release \
  software-properties-common python3-dev python3-pip zsh \
  libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 \
  ffmpeg libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
  libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev \
  liblzma-dev
success "System packages installed."

# =============================================================================
# 2. ROCm (AMD GPU compute stack)
# =============================================================================
header "Installing ROCm ${ROCM_VERSION}"

# AMD GPU passthrough in WSL2 ships the KFD driver via the Windows host —
# we only need the ROCm userspace (--no-dkms).
ROCM_INSTALLER_URL="https://repo.radeon.com/amdgpu-install/${ROCM_VERSION}/ubuntu/${UBUNTU_CODENAME}/amdgpu-install_${ROCM_VERSION}.60400-1_all.deb"
ROCM_DEB="/tmp/amdgpu-install.deb"

if ! command -v rocminfo &>/dev/null; then
  info "Downloading amdgpu-install..."
  wget -q "$ROCM_INSTALLER_URL" -O "$ROCM_DEB" \
    || fatal "Could not download ROCm installer. Check https://rocm.docs.amd.com for the current URL."

  sudo dpkg -i "$ROCM_DEB"
  sudo apt-get update -qq
  # --no-dkms is critical for WSL2 — kernel modules live on the Windows side
  sudo amdgpu-install -y --usecase=rocm,hip --no-dkms
  success "ROCm installed."
else
  success "ROCm already present ($(rocminfo 2>/dev/null | grep -m1 'ROCm' || echo 'installed'))."
fi

# Add current user to render/video groups
sudo usermod -aG render,video "$USER" 2>/dev/null || true

# Persist ROCm env vars
ROCM_ENV_SNIPPET='
# ROCm  —  RX 7600 XT (gfx1102, Navi 33, RDNA 3)
export ROCM_PATH=/opt/rocm
export PATH="$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib64:${LD_LIBRARY_PATH:-}"
# PyTorch/vLLM wheels ship kernels for gfx1100; override so the 7600 XT (gfx1102) uses them.
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export PYTORCH_ROCM_ARCH=gfx1100
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
'
if ! grep -q "ROCM_PATH" "$RC_FILE"; then
  echo "$ROCM_ENV_SNIPPET" >> "$RC_FILE"
  success "ROCm env vars added to $RC_FILE."
fi
# Also write a sourceable file for shell-agnostic use
echo "$ROCM_ENV_SNIPPET" > "$HOME/.config/rocm_env.sh"

export ROCM_PATH=/opt/rocm
export PATH="$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib64:${LD_LIBRARY_PATH:-}"

# =============================================================================
# 3. uv — Python package & project manager
# =============================================================================
header "Installing uv (Python toolchain)"

if ! command -v uv &>/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  success "uv installed: $(uv --version)"
else
  uv self update 2>/dev/null || true
  success "uv already present: $(uv --version)"
fi

# Add uv to PATH persistently
if ! grep -q '\.local/bin' "$RC_FILE"; then
  echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$RC_FILE"
fi
export PATH="$HOME/.local/bin:$PATH"

# Install Python via uv
uv python install "$PYTHON_VERSION"
success "Python ${PYTHON_VERSION} managed by uv."

# =============================================================================
# 4. Python virtual environment (project root)
# =============================================================================
header "Creating Python virtual environment"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -d .venv ]]; then
  uv venv --python "$PYTHON_VERSION" .venv
  success "Created .venv"
fi

# Install project deps
uv sync --extra rocm
success "Python dependencies installed into .venv."

# =============================================================================
# 5. Ollama
# =============================================================================
header "Installing Ollama"

if ! command -v ollama &>/dev/null; then
  info "Running Ollama install script..."
  curl -fsSL https://ollama.com/install.sh | sh
  success "Ollama installed: $(ollama --version)"
else
  success "Ollama already present: $(ollama --version)"
fi

# Systemd is typically absent in WSL2; provide a launcher script instead
cat > "$SCRIPT_DIR/scripts/start_ollama.sh" << 'EOF'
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
EOF
chmod +x "$SCRIPT_DIR/scripts/start_ollama.sh"
success "Ollama start script: scripts/start_ollama.sh"

# =============================================================================
# 6. vLLM (ROCm wheel)
# =============================================================================
header "Installing vLLM (ROCm build)"

# vLLM publishes ROCm wheels separately. Check https://docs.vllm.ai/en/latest/
# for the latest wheel URL for your ROCm version.
VLLM_ROCM_INDEX="https://download.pytorch.org/whl/rocm${ROCM_VERSION/./}"

info "Installing PyTorch + vLLM for ROCm ${ROCM_VERSION}..."
uv pip install --index-url "$VLLM_ROCM_INDEX" \
  torch torchvision torchaudio \
  --extra-index-url https://pypi.org/simple

# vLLM ROCm wheel (may lag behind PyPI release; adjust version as needed)
uv pip install vllm --extra-index-url "$VLLM_ROCM_INDEX" || \
  warn "vLLM install failed — may need a newer ROCm wheel. See: https://docs.vllm.ai/en/latest/getting_started/amd-installation.html"

# Launcher helper
cat > "$SCRIPT_DIR/scripts/start_vllm.sh" << 'VLLM_EOF'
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
VLLM_EOF
chmod +x "$SCRIPT_DIR/scripts/start_vllm.sh"
success "vLLM start script: scripts/start_vllm.sh"

# =============================================================================
# 7. Node.js via nvm
# =============================================================================
header "Installing Node.js ${NODE_VERSION} via nvm"

export NVM_DIR="$HOME/.nvm"
if [[ ! -d "$NVM_DIR" ]]; then
  # Tell nvm's install script which RC file to append to
  PROFILE="$RC_FILE" curl -o- "https://raw.githubusercontent.com/nvm-sh/nvm/v${NVM_VERSION}/install.sh" | bash
  success "nvm installed (config written to $RC_FILE)."
fi

# Source nvm inside this bash session
# shellcheck source=/dev/null
[ -s "$NVM_DIR/nvm.sh" ] && source "$NVM_DIR/nvm.sh"

if ! nvm ls "$NODE_VERSION" &>/dev/null 2>&1; then
  nvm install "$NODE_VERSION"
  nvm alias default "$NODE_VERSION"
fi
nvm use "$NODE_VERSION"
success "Node.js: $(node --version)  npm: $(npm --version)"

# Install project Node deps
cd "$SCRIPT_DIR"
npm install
success "Node.js dependencies installed."

# =============================================================================
# 8. ComfyUI (image generation)
# =============================================================================
header "Setting up ComfyUI"

if [[ ! -d "$COMFYUI_DIR" ]]; then
  git clone https://github.com/comfyanonymous/ComfyUI.git "$COMFYUI_DIR"
  success "ComfyUI cloned to $COMFYUI_DIR"

  cd "$COMFYUI_DIR"
  # Create a dedicated venv for ComfyUI to avoid dependency conflicts
  uv venv --python "$PYTHON_VERSION" .venv
  source .venv/bin/activate

  pip install --index-url "$VLLM_ROCM_INDEX" torch torchvision torchaudio \
    --extra-index-url https://pypi.org/simple

  pip install -r requirements.txt
  deactivate
else
  success "ComfyUI already present at $COMFYUI_DIR"
fi

# Launcher helper
cat > "$SCRIPT_DIR/scripts/start_comfyui.sh" << 'COMFY_EOF'
#!/usr/bin/env bash
# Start ComfyUI (AMD ROCm)
set -euo pipefail

COMFYUI_DIR="${COMFYUI_DIR:-$HOME/comfyui}"
source "$COMFYUI_DIR/.venv/bin/activate"

python "$COMFYUI_DIR/main.py" \
  --listen 0.0.0.0 \
  --port 8188 \
  "${@}"
COMFY_EOF
chmod +x "$SCRIPT_DIR/scripts/start_comfyui.sh"
success "ComfyUI start script: scripts/start_comfyui.sh"

# =============================================================================
# 9. Smoke tests
# =============================================================================
header "Running smoke tests"

source "$SCRIPT_DIR/.venv/bin/activate"

python - << 'PYTEST'
import importlib, sys
passed, failed = [], []
for pkg in ["torch", "ollama", "openai", "sentence_transformers", "transformers", "PIL"]:
    try:
        importlib.import_module(pkg)
        passed.append(pkg)
    except ImportError:
        failed.append(pkg)
print(f"  Python imports OK : {', '.join(passed)}")
if failed:
    print(f"  MISSING           : {', '.join(failed)}", file=sys.stderr)

import torch
print(f"  PyTorch           : {torch.__version__}")
print(f"  ROCm available    : {torch.cuda.is_available()}  (device count: {torch.cuda.device_count()})")
if torch.cuda.is_available():
    print(f"  GPU               : {torch.cuda.get_device_name(0)}")
PYTEST

node -e "
const pkgs = ['ollama','openai'];
pkgs.forEach(p => { try { require(p); console.log('  Node.js import OK :', p); } catch(e) { console.error('  MISSING:', p); } });
"

# =============================================================================
# Done
# =============================================================================
header "Setup complete!"
cat << DONE
Services can be started with:

  ./scripts/start_ollama.sh          # Ollama (port 11434)
  ./scripts/start_vllm.sh            # vLLM   (port 8000)
  ./scripts/start_comfyui.sh         # ComfyUI (port 8188)

Pull a model to try immediately (fits in 16 GB VRAM with room to spare):
  ollama pull qwen2.5:7b             #  4.7 GB
  ollama pull qwen2.5:14b            #  9.0 GB  <-- sweet spot for your 7600 XT
  ollama pull nomic-embed-text       #  274 MB  (embeddings)

GPU notes for RX 7600 XT (gfx1102, 16 GB):
  HSA_OVERRIDE_GFX_VERSION=11.0.0 is set — uses gfx1100 kernels from wheels.
  To verify GPU is being used after starting Ollama:
    watch -n1 rocm-smi
  To verify in Python:
    python -c "import torch; print(torch.cuda.get_device_name(0))"

NOTE: Open a new shell (or run: source ${RC_FILE}) to pick up PATH/env changes.
See: https://rocm.docs.amd.com/en/latest/
DONE
