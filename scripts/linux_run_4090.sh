#!/usr/bin/env bash
# Production launcher for Linux RTX 4090 (supports single-GPU or multi-GPU parallel sharding)
#
# Examples:
#   # Single 4090 — 500 frames @ 1080p Cycles OptiX 64 spp + Phase 3 SDXL Dual-CN AI Refine:
#   N=500 SAMPLES=64 GPUS=0 RUN_AI_REFINE=1 bash scripts/linux_run_4090.sh
#
#   # 4x RTX 4090 parallel — 2000 frames total (500 per GPU) in ~1 hour:
#   N=500 SAMPLES=64 GPUS=0,1,2,3 RUN_AI_REFINE=1 bash scripts/linux_run_4090.sh
#
#   # Fast 720p Cycles-only run (skip AI refine):
#   N=500 RES_X=1280 RES_Y=720 SAMPLES=48 GPUS=0 RUN_AI_REFINE=0 bash scripts/linux_run_4090.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Configurable parameters (override via env)
N="${N:-500}"                          # Samples PER GPU
SAMPLES="${SAMPLES:-64}"               # Cycles OptiX samples (64-96 recommended on 4090)
ENGINE="${ENGINE:-CYCLES}"             # CYCLES (OptiX) or EEVEE
RES_X="${RES_X:-1920}"
RES_Y="${RES_Y:-1080}"
SEED_BASE="${SEED_BASE:-20261224}"
OUT_PREFIX="${OUT_PREFIX:-output_4090}"
GPUS="${GPUS:-0}"                      # e.g. "0" or "0,1,2,3"
SINGLE_BASE="${SINGLE_BASE:-0}"        # Set 1 to skip 6-character DR build & use base blend only
RUN_AI_REFINE="${RUN_AI_REFINE:-1}"    # Hybrid Selective-AI Default = 1 (clothes_hair_only: ONLY clothes & hair AI-refined; hands/shoes/products/2K PBR floor 100% locked!)
AI_BACKEND="${AI_BACKEND:-diffusers}"  # diffusers (SDXL Dual-CN + LoRA v2, audited default) or flux (experimental)
DENOISE="${DENOISE:-0.52}"
HAND_MODE="${HAND_MODE:-3d_photometric}"
BG_DENOISE="${BG_DENOISE:-0.62}"
BG_DEPTH_STRENGTH="${BG_DEPTH_STRENGTH:-0.52}"
DEPTH_STRENGTH="${DEPTH_STRENGTH:-0.60}"
CANNY_STRENGTH="${CANNY_STRENGTH:-0.35}"
FISHEYE_PROB="${FISHEYE_PROB:-0.0}"    # 0.0 recommended (distortion-free 13.0-14.2mm CCTV lens)
PHONE_PROB="${PHONE_PROB:-0.0}"        # Disabled by default (set e.g. 0.55 to opt in)
AI_SCOPE="${AI_SCOPE:-clothes_hair_only}"  # clothes_hair_only (audited zero-defect default), person_only, or person_and_bg
if [ "$AI_BACKEND" = "flux" ]; then
  LORA_PATH="${LORA_PATH:-$ROOT_DIR/models/real_cooler_flux_lora}"
  LORA_SCALE="${LORA_SCALE:-0.85}"
else
  LORA_PATH="${LORA_PATH:-$ROOT_DIR/models/real_cooler_sdxl_lora_v2}"
  LORA_SCALE="${LORA_SCALE:-0.84}"
fi
USE_OSD="${USE_OSD:-1}"                # Set 1 to overlay authentic CCTV timestamp + CAM label
MIN_BLENDER_VRAM_MIB="${MIN_BLENDER_VRAM_MIB:-5000}"
MIN_SDXL_VRAM_MIB="${MIN_SDXL_VRAM_MIB:-15000}"

# Auto-detect SDXL venv Python if available
if [ -z "${SDXL_PYTHON:-}" ]; then
  if [ -x "$HOME/.venvs/data_gen_sdxl/bin/python" ]; then
    SDXL_PYTHON="$HOME/.venvs/data_gen_sdxl/bin/python"
  else
    SDXL_PYTHON="python3"
  fi
fi

# Mainland China HuggingFace mirror (override with HF_ENDPOINT=https://huggingface.co if outside China)
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

check_gpu_vram() {
  local gid="$1"
  local need_mib="$2"
  local stage="$3"
  if command -v nvidia-smi >/dev/null 2>&1; then
    local free_mib
    free_mib=$(nvidia-smi --id="$gid" --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    echo "[GPU ${gid}] Free VRAM before ${stage}: ${free_mib} MiB (need >= ${need_mib} MiB)"
    if [ "${free_mib:-0}" -lt "$need_mib" ]; then
      echo "[ERROR][GPU ${gid}] Insufficient free VRAM (${free_mib} < ${need_mib} MiB) for ${stage}. Aborting to protect running jobs!"
      return 1
    fi
  fi
}

# Auto-detect Blender if BLENDER_EXE not explicitly set
if [ -z "${BLENDER_EXE:-}" ]; then
  if command -v blender >/dev/null 2>&1; then
    export BLENDER_EXE="$(command -v blender)"
  elif [ -x "$HOME/opt/blender-5.3.0/blender" ]; then
    export BLENDER_EXE="$HOME/opt/blender-5.3.0/blender"
  elif [ -x "/opt/blender/blender" ]; then
    export BLENDER_EXE="/opt/blender/blender"
  fi
fi

echo "=== RTX 4090 Linux Pipeline ==="
echo "  BLENDER_EXE   : ${BLENDER_EXE:-auto}"
echo "  GPUS          : ${GPUS} (N=${N} samples/GPU, ${RES_X}x${RES_Y}, ${ENGINE} ${SAMPLES}spp)"
echo "  RUN_AI_REFINE : ${RUN_AI_REFINE} (scope=${AI_SCOPE}, denoise=${DENOISE}, HF_ENDPOINT=${HF_ENDPOINT})"

# Step 1: Ensure 6 East Asian DR character .blend files exist (once, ~50s)
if [ "$SINGLE_BASE" = "0" ] && [ ! -f "$ROOT_DIR/assets/dr_characters/manifest.json" ]; then
  echo "=== [Step 1] Building 6 East Asian DR character bases (~50s, one-time) ==="
  python3 "$ROOT_DIR/scripts/02_randomize_characters.py"
fi

# Step 2 + Step 3: Launch one worker per GPU in parallel
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
PIDS=()

run_gpu_worker() {
  local gid="$1"
  local idx="$2"
  local out_dir="${ROOT_DIR}/${OUT_PREFIX}_gpu${gid}"
  local seed=$((SEED_BASE + idx * 100000))
  local extra_flags=()
  if [ "$SINGLE_BASE" = "1" ]; then
    extra_flags+=(--single-base)
  fi
  if [ "${RESUME:-0}" = "1" ]; then
    extra_flags+=(--resume)
  fi

  check_gpu_vram "$gid" "$MIN_BLENDER_VRAM_MIB" "Blender Cycles" || return 1
  echo "[GPU ${gid}] Starting Blender ${ENGINE} batch (N=${N}, seed=${seed}) -> ${out_dir}"
  local osd_post_flags=()
  if [ "$USE_OSD" = "1" ]; then
    osd_post_flags+=(--osd)
  fi
  python3 "$ROOT_DIR/scripts/04b_batch_multi_character.py" \
    --gpu-id "$gid" \
    --n "$N" \
    --seed "$seed" \
    --out "$out_dir" \
    --engine "$ENGINE" \
    --samples "$SAMPLES" \
    --res-x "$RES_X" \
    --res-y "$RES_Y" \
    --phone-prob "$PHONE_PROB" \
    --fisheye-prob "$FISHEYE_PROB" \
    --isp \
    "${osd_post_flags[@]}" \
    "${extra_flags[@]}"

  if [ "$RUN_AI_REFINE" = "1" ]; then
    check_gpu_vram "$gid" "$MIN_SDXL_VRAM_MIB" "SDXL LoRA AI Refine" || return 1
    local lora_flags=()
    if [ -n "$LORA_PATH" ] && [ -e "$LORA_PATH" ]; then
      lora_flags+=(--lora-path "$LORA_PATH" --lora-scale "$LORA_SCALE")
    fi
    local osd_flags=()
    if [ "$USE_OSD" = "1" ]; then
      osd_flags+=(--osd)
    fi
    echo "[GPU ${gid}] Starting Phase 3 AI Sim2Real (backend=${AI_BACKEND}) -> ${out_dir}/images_ai"
    CUDA_VISIBLE_DEVICES="$gid" "$SDXL_PYTHON" "$ROOT_DIR/scripts/07_ai_refine.py" \
      "$out_dir" \
      --backend "$AI_BACKEND" \
      --scope "$AI_SCOPE" \
      --bg-denoise "$BG_DENOISE" \
      --bg-depth-strength "$BG_DEPTH_STRENGTH" \
      --denoise "$DENOISE" \
      --depth-strength "$DEPTH_STRENGTH" \
      --canny-strength "$CANNY_STRENGTH" \
      --hand-mode "$HAND_MODE" \
      "${lora_flags[@]}" \
      --cctv-finish \
      "${osd_flags[@]}"
  fi
  echo "[GPU ${gid}] ALL DONE -> ${out_dir}"
}

for idx in "${!GPU_ARR[@]}"; do
  gid="${GPU_ARR[$idx]}"
  if [ "${#GPU_ARR[@]}" -eq 1 ]; then
    run_gpu_worker "$gid" "$idx"
  else
    run_gpu_worker "$gid" "$idx" > "${ROOT_DIR}/${OUT_PREFIX}_gpu${gid}.log" 2>&1 &
    PIDS+=($!)
    echo "Spawned background worker on GPU ${gid} (PID $!, log: ${OUT_PREFIX}_gpu${gid}.log)"
  fi
done

if [ "${#PIDS[@]}" -gt 0 ]; then
  echo "Waiting for ${#PIDS[@]} GPU workers to finish..."
  FAIL=0
  for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
      FAIL=1
    fi
  done
  if [ "$FAIL" -ne 0 ]; then
    echo "[ERROR] One or more GPU workers failed! Check ${OUT_PREFIX}_gpu*.log."
    exit 1
  fi
  echo "=== ALL ${#GPU_ARR[@]} RTX 4090 WORKERS COMPLETED CLEANLY ==="
fi
