#!/usr/bin/env bash
# =============================================================================
# ROCm WSL2 Setup Script for AMD RX 7600 XT (gfx1102 / RDNA 3 / Navi 33)
# =============================================================================
#
# IMPORTANT: The RX 7600 XT (gfx1102) is NOT officially supported by AMD ROCm.
# Official WSL2 support covers RX 7700 and above (from the 7000 series).
# This script uses the HSA_OVERRIDE_GFX_VERSION=11.0.0 workaround to make
# ROCm treat the gfx1102 GPU as gfx1100 (Navi 31), which is supported.
#
# PREREQUISITES (on Windows host):
#   1. Windows 11 (or Windows 10 21H2+) with WSL2 enabled
#   2. AMD Adrenalin drivers installed — recommended: "AMD Software: Adrenalin
#      Edition 26.1.1" or newer (this version has WSL2 ROCm support)
#      Download: https://www.amd.com/en/support/download/drivers.html
#   3. WSL2 with Ubuntu 22.04 or 24.04 installed:
#        wsl --install -d Ubuntu-22.04
#      or
#        wsl --install -d Ubuntu-24.04
#   4. Make sure WSL2 kernel is up to date:
#        wsl --update
#
# USAGE:
#   chmod +x scripts/setup_rocm_wsl.sh
#   ./scripts/setup_rocm_wsl.sh
#
# =============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

info()  { echo -e "${BLUE}[INFO]${NC} $*"; }
ok()    { echo -e "${GREEN}[OK]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }

# ---------------------------------------------------------------------------
# Step 0: Detect environment
# ---------------------------------------------------------------------------
info "Checking environment..."

if ! grep -qi microsoft /proc/version 2>/dev/null; then
    error "This script is intended to run inside WSL2. Exiting."
    exit 1
fi
ok "Running inside WSL2."

# Check if /dev/dri exists (GPU passthrough from Windows driver)
if [ -d /dev/dri ]; then
    ok "/dev/dri exists — GPU passthrough is available."
    ls -la /dev/dri/
else
    warn "/dev/dri not found — AMD ROCm GPU passthrough is not active."
    warn ""
    warn "This means the AMD Adrenalin driver is not exposing the GPU to WSL2."
    warn "Even if /dev/dxg exists (DirectX passthrough), ROCm needs /dev/dri."
    warn ""
    warn "Try these steps from PowerShell on Windows:"
    warn "  1. wsl --shutdown        (then reopen WSL)"
    warn "  2. wsl --update          (update WSL kernel)"
    warn "  3. Verify driver version: Must be 'AMD Software: Adrenalin Edition'"
    warn "     version 26.1.1 or newer (not just 'Adrenalin with AI')."
    warn "     Check: AMD Software > Settings > System > Software Version"
    warn "  4. Reinstall driver with 'WSL support' option if available."
    warn ""
    if [ -c /dev/dxg ]; then
        info "/dev/dxg exists — DirectX GPU passthrough works, but ROCm needs /dev/dri."
        info "This usually means the Adrenalin driver version lacks WSL2 ROCm support."
    fi
    warn "Continuing anyway, but ROCm will likely not work without /dev/dri."
    echo ""
    read -rp "Press Enter to continue or Ctrl+C to abort... "
fi

# ---------------------------------------------------------------------------
# Step 1: System update
# ---------------------------------------------------------------------------
info "Updating system packages..."
sudo apt-get update -y
sudo apt-get dist-upgrade -y

# ---------------------------------------------------------------------------
# Step 2: Install dependencies
# ---------------------------------------------------------------------------
info "Installing required dependencies..."
sudo apt-get install -y \
    wget \
    gnupg2 \
    software-properties-common \
    python3 \
    python3-pip \
    python3-venv \
    python3-setuptools \
    python3-wheel \
    curl \
    git \
    libstdc++-12-dev

# ---------------------------------------------------------------------------
# Step 3: Add ROCm repository & install ROCm
# ---------------------------------------------------------------------------
info "Adding ROCm APT repository..."

# Detect Ubuntu version
UBUNTU_VERSION=$(lsb_release -rs)
case "$UBUNTU_VERSION" in
    22.04)
        UBUNTU_CODENAME="jammy"
        ;;
    24.04)
        UBUNTU_CODENAME="noble"
        ;;
    *)
        warn "Ubuntu $UBUNTU_VERSION is not officially supported. Trying noble..."
        UBUNTU_CODENAME="noble"
        ;;
esac

# Download and install amdgpu-install package
AMDGPU_INSTALL_URL="https://repo.radeon.com/amdgpu-install/7.2/ubuntu/${UBUNTU_CODENAME}/amdgpu-install_7.2.70200-1_all.deb"
info "Downloading amdgpu-install from: $AMDGPU_INSTALL_URL"
wget -q "$AMDGPU_INSTALL_URL" -O /tmp/amdgpu-install.deb
sudo apt-get install -y /tmp/amdgpu-install.deb
rm /tmp/amdgpu-install.deb

sudo apt-get update -y

# In WSL2, we do NOT install the kernel driver (amdgpu-dkms).
# The Windows host driver handles GPU access. We only need the ROCm userspace.
info "Installing ROCm userspace libraries (no kernel driver needed in WSL2)..."
sudo apt-get install -y rocm

# Add user to render and video groups
sudo usermod -a -G render,video "$USER"
ok "ROCm installed. User added to render & video groups."

# ---------------------------------------------------------------------------
# Step 4: Set up environment variables
# ---------------------------------------------------------------------------
info "Configuring environment variables..."

ROCM_ENV_FILE="$HOME/.rocm_env"
cat > "$ROCM_ENV_FILE" << 'ENVEOF'
# =============================================================================
# ROCm environment for RX 7600 XT (gfx1102) on WSL2
# =============================================================================

# ROCm path
export ROCM_HOME=/opt/rocm
export PATH=$ROCM_HOME/bin:$ROCM_HOME/llvm/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_HOME/lib:$ROCM_HOME/lib64:${LD_LIBRARY_PATH:-}

# CRITICAL: Override GFX version for unsupported gfx1102 GPU
# This tells ROCm to treat xour RX 7600 XT (gfx1102) as gfx1100 (RX 7900 XTX)
export HSA_OVERRIDE_GFX_VERSION=11.0.0

# Optional: Select which GPU to use (useful if you have an iGPU)
# export HIP_VISIBLE_DEVICES=0
# export ROCR_VISIBLE_DEVICES=0

# Optional: Suppress some non-critical warnings
export HSA_ENABLE_SDMA=0
ENVEOF

# Source it in .bashrc if not already there
if ! grep -q "source.*\.rocm_env" "$HOME/.bashrc" 2>/dev/null; then
    echo "" >> "$HOME/.bashrc"
    echo "# ROCm environment" >> "$HOME/.bashrc"
    echo "source $ROCM_ENV_FILE" >> "$HOME/.bashrc"
fi

# Also add to .zshrc if zsh is used
if [ -f "$HOME/.zshrc" ]; then
    if ! grep -q "source.*\.rocm_env" "$HOME/.zshrc" 2>/dev/null; then
        echo "" >> "$HOME/.zshrc"
        echo "# ROCm environment" >> "$HOME/.zshrc"
        echo "source $ROCM_ENV_FILE" >> "$HOME/.zshrc"
    fi
fi

# Source for current session
source "$ROCM_ENV_FILE"
ok "Environment variables configured in $ROCM_ENV_FILE"

# ---------------------------------------------------------------------------
# Step 5: Verify ROCm installation
# ---------------------------------------------------------------------------
info "Verifying ROCm installation..."

if command -v rocminfo &>/dev/null; then
    ok "rocminfo is available."
    echo ""
    info "Running rocminfo (look for your GPU agent)..."
    rocminfo 2>&1 | grep -E "(Name:|Marketing Name:|Device Type:)" || warn "Could not parse rocminfo output"
    echo ""
else
    warn "rocminfo not found. You may need to log out and back in, or source ~/.rocm_env"
fi

if command -v rocm-smi &>/dev/null; then
    info "Running rocm-smi..."
    rocm-smi 2>&1 || warn "rocm-smi may not be fully supported in WSL2"
    echo ""
fi

# ---------------------------------------------------------------------------
# Step 6: Install PyTorch with ROCm support
# ---------------------------------------------------------------------------
info "Setting up Python virtual environment with PyTorch + ROCm..."

VENV_DIR="$HOME/rocm-pytorch-venv"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip setuptools wheel

# Install PyTorch with ROCm 6.2.4 support (latest stable with ROCm)
# Check https://pytorch.org/get-started/locally/ for the latest command
info "Installing PyTorch with ROCm support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2.4

ok "PyTorch installed in virtual environment: $VENV_DIR"

# ---------------------------------------------------------------------------
# Step 7: Test PyTorch + ROCm
# ---------------------------------------------------------------------------
info "Testing PyTorch ROCm integration..."

python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'ROCm available:  {torch.cuda.is_available()}')
print(f'HIP version:     {torch.version.hip}')
if torch.cuda.is_available():
    print(f'GPU count:       {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i}:           {torch.cuda.get_device_name(i)}')
    # Quick compute test
    x = torch.randn(3, 3).cuda()
    y = torch.randn(3, 3).cuda()
    z = x @ y
    print(f'GPU compute test: PASSED (matrix multiply on GPU)')
else:
    print('WARNING: ROCm/HIP not available to PyTorch!')
    print('Make sure HSA_OVERRIDE_GFX_VERSION=11.0.0 is set')
    print('and the AMD Adrenalin Windows driver supports WSL2.')
"

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo ""
echo "============================================================================="
ok "ROCm WSL2 setup complete for RX 7600 XT!"
echo "============================================================================="
echo ""
info "Key points to remember:"
echo "  - The RX 7600 XT is NOT officially supported — this uses a GFX version override"
echo "  - HSA_OVERRIDE_GFX_VERSION=11.0.0 is set in ~/.rocm_env"
echo "  - Python venv with PyTorch: source $VENV_DIR/bin/activate"
echo "  - If GPU is not detected, ensure Windows AMD Adrenalin driver >= 26.1.1"
echo "  - Some ROCm features (amd-smi, profiling) may not work in WSL2"
echo ""
info "To activate the PyTorch environment in the future:"
echo "  source $VENV_DIR/bin/activate"
echo ""
info "Useful commands:"
echo "  rocminfo              # Show ROCm device info"
echo "  rocm-smi              # GPU status (limited in WSL2)"
echo "  python -c 'import torch; print(torch.cuda.is_available())'  # Test PyTorch"
echo ""
warn "If you encounter issues, try:"
echo "  1. Update Windows AMD driver to latest Adrenalin Edition"
echo "  2. Run 'wsl --update' from PowerShell"
echo "  3. Log out and back into WSL2 (for group membership changes)"
echo "  4. Check /dev/dri exists (ls -la /dev/dri)"
echo ""
