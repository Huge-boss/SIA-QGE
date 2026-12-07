#!/usr/bin/env bash
# Stage 2: QGE + LLM-LoRA instruction tuning (1 epoch). Usage: run_stage2.sh {music_avqa|avqa_tsinghua|avsd}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATASET=${1:?usage: $0 {music_avqa|avqa_tsinghua|avsd}}
MODEL=${MODEL:-XXX/llava-onevision-qwen2-7b-ov}
export SIGLIP_CACHE_DIR=${SIGLIP_CACHE_DIR:-XXX/siglip-so400m-patch14-384}
OUT=${OUT:-XXX/outputs/sia_qge}
NGPU=${NGPU:-1}
case "${DATASET}" in
  music_avqa)    ROOT=${MUSIC_AVQA_ROOT:-XXX/MUSIC-AVQA} ;;
  avqa_tsinghua) ROOT=${AVQA_TSINGHUA_ROOT:-XXX/AVQA-Tsinghua} ;;
  avsd)          ROOT=${AVSD_ROOT:-XXX/AVSD} ;;
  *) echo "unknown dataset ${DATASET}" >&2; exit 1 ;;
esac

# effective batch = NGPU x grad_accum -> keep NGPU x GRAD_ACCUM = 16 for the paper setting
GRAD_ACCUM=${GRAD_ACCUM:-$((16 / NGPU))}
torchrun --nproc_per_node="${NGPU}" scripts/train_qge.py \
  --model-path "${MODEL}" \
  --vision-adapter "${OUT}/stage1/vision_adapter" \
  --dataset "${DATASET}" --data-root "${ROOT}" \
  --output-dir "${OUT}/stage2_${DATASET}" \
  --epochs 1 --lr 1e-4 --grad-accum "${GRAD_ACCUM}" --warmup-ratio 0.03 \
  --lora-r 32 --lora-alpha 16 --lora-dropout 0.05 \
  --qge-layers 16 20 --qge-inner 256 --qge-heads 8 \
  --n-rgb 4 --n-mel 4
