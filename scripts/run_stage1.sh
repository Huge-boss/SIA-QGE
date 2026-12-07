#!/usr/bin/env bash
# Stage 1: Spectrogram-as-Image Alignment (vision-side LoRA, 5 epochs) on the unlabeled MUSIC-AVQA videos (paper: ~9.3k).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL=${MODEL:-XXX/llava-onevision-qwen2-7b-ov}          # LLaVA-OneVision-Qwen2-7B
export SIGLIP_CACHE_DIR=${SIGLIP_CACHE_DIR:-XXX/siglip-so400m-patch14-384}
MUSIC_AVQA_ROOT=${MUSIC_AVQA_ROOT:-XXX/MUSIC-AVQA}
OUT=${OUT:-XXX/outputs/sia_qge}
NGPU=${NGPU:-1}

torchrun --nproc_per_node="${NGPU}" scripts/train_sia.py \
  --model-path "${MODEL}" \
  --data music_unlabeled="${MUSIC_AVQA_ROOT}" \
  --output-dir "${OUT}/stage1" \
  --epochs 5 --lr 2e-5 --lam 1.0 --beta 0.01 \
  --lora-r 64 --lora-alpha 128 --lora-dropout 0.05 \
  --n-mel 4 --ref-videos 32 --ref-frames 8
