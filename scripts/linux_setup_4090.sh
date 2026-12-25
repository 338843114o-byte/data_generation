#!/usr/bin/env bash
# One-shot Linux RTX 4090 environment setup for MPFB2 v5 + Phase 1-3 Photorealistic Pipeline
# Usage:
#   bash scripts/linux_setup_4090.sh
# Optional env overrides:
#   BLENDER_VER=5.3.0 INSTALL_DIR=$HOME/opt/blender SKIP_MPFB_ASSETS=0 SKIP_AI_DEPS=0

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BLENDER_VER="${BLENDER_VER:-5.3.0}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/opt/blender-${BLENDER_VER}}"
SKIP_MPFB_ASSETS="${SKIP_MPFB_ASSETS:-0}"
SKIP_AI_DEPS="${SKIP_AI_DEPS:-0}"

echo "=== [1/4] Checking Git LFS assets ==="
if command -v git-lfs >/dev/null 2>&1; then
  (cd "$ROOT_DIR" && git lfs pull)
else
  echo "[WARN] git-lfs not installed. Ensure assets/Vending_MPFB2_人物底座.blend (~129MB) & assets/hdris/*.hdr are present."
fi

echo "=== [2/4] Checking / Installing Blender ${BLENDER_VER} (Linux x64) ==="
BLENDER_BIN="${BLENDER_EXE:-$(command -v blender || true)}"
if [ -z "$BLENDER_BIN" ] && [ -x "${INSTALL_DIR}/blender" ]; then
  BLENDER_BIN="${INSTALL_DIR}/blender"
fi

if [ -z "$BLENDER_BIN" ]; then
  TAR_NAME="blender-${BLENDER_VER}-linux-x64.tar.xz"
  URL="https://download.blender.org/release/Blender${BLENDER_VER%.*}/${TAR_NAME}"
  echo "Downloading Blender ${BLENDER_VER} from ${URL} ..."
  mkdir -p "$(dirname "$INSTALL_DIR")"
  TMP_TAR="/tmp/${TAR_NAME}"
  curl -fL "$URL" -o "$TMP_TAR"
  mkdir -p "$INSTALL_DIR"
  tar -xf "$TMP_TAR" --strip-components=1 -C "$INSTALL_DIR"
  rm -f "$TMP_TAR"
  BLENDER_BIN="${INSTALL_DIR}/blender"
fi

echo "Using Blender: $BLENDER_BIN"
"$BLENDER_BIN" --version | head -n 2

echo "=== [3/4] Installing MPFB2 Extension + 5 CC0 MakeHuman Asset Packs ==="
if [ "$SKIP_MPFB_ASSETS" = "0" ]; then
  # Install MPFB2 from official Blender Extensions repository
  "$BLENDER_BIN" --online-mode --command extension repo-sync --all || true
  "$BLENDER_BIN" --online-mode --command extension install --repo blender_org mpfb -e || \
    echo "[WARN] Auto-install of mpfb extension failed; if offline, copy ~/.config/blender/5.3/extensions from local machine."

  MPFB_DATA="$HOME/.config/blender/${BLENDER_VER%.*}/extensions/.user/blender_org/mpfb/data"
  mkdir -p "$MPFB_DATA"

  # Official CC0 MakeHuman asset packs used by configs/dr_characters_asian.json
  PACK_BASE="https://files.makehumancommunity.org/asset_packs"
  for PACK in makehuman_system_assets skins01 hands01 shirts01 pants01; do
    STAMP="${MPFB_DATA}/.${PACK}.installed"
    if [ -f "$STAMP" ]; then
      echo "  [OK] CC0 pack already installed: ${PACK}"
      continue
    fi
    ZIP_PATH="/tmp/${PACK}.zip"
    echo "  Downloading CC0 pack: ${PACK} ..."
    if curl -fL "${PACK_BASE}/${PACK}.zip" -o "$ZIP_PATH"; then
      python3 -c "import zipfile; zipfile.ZipFile('${ZIP_PATH}').extractall('${MPFB_DATA}')"
      touch "$STAMP"
      rm -f "$ZIP_PATH"
    else
      echo "  [WARN] Could not download ${PACK}.zip directly. You can copy %APPDATA%\\Blender Foundation\\Blender\\5.3\\extensions\\.user\\blender_org\\mpfb\\data from Windows to ${MPFB_DATA}."
    fi
  done
else
  echo "Skipping MPFB2 asset packs (SKIP_MPFB_ASSETS=1)."
fi

echo "=== [4/4] Installing Python dependencies (Postprocess + Phase 3 SDXL Dual-CN) ==="
python3 -m pip install --upgrade pip
python3 -m pip install numpy pillow opencv-python-headless
if [ "$SKIP_AI_DEPS" = "0" ]; then
  TORCH_VER="$(python3 -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'none')"
  echo "Detected PyTorch: ${TORCH_VER}"
  if [[ "$TORCH_VER" == 2.0.* ]] || [[ "$TORCH_VER" == 2.1.* ]]; then
    echo "Pinning tested SDXL + ControlNet + LoRA versions compatible with PyTorch ${TORCH_VER} (avoiding Flux/PyTorch>=2.3 API mismatches)..."
    python3 -m pip install "diffusers==0.27.2" "transformers==4.39.3" "peft==0.10.0" "accelerate==0.29.3" safetensors
  else
    python3 -m pip install diffusers transformers peft accelerate safetensors
  fi
  echo "[TIP] For multi-GPU production servers, isolating 07_ai_refine.py in a dedicated conda env (torch>=2.3+cu121) is recommended."
fi

echo ""
echo "=== SETUP COMPLETE ==="
echo "Export Blender path if not in PATH:"
echo "  export BLENDER_EXE=\"${BLENDER_BIN}\""
echo "Then launch production run on RTX 4090:"
echo "  N=500 SAMPLES=64 GPUS=0 bash scripts/linux_run_4090.sh"
