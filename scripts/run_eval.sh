#!/usr/bin/env bash
# Evaluation. Usage: run_eval.sh {music_avqa|avqa_tsinghua|avsd}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATASET=${1:?usage: $0 {music_avqa|avqa_tsinghua|avsd}}
MODEL=${MODEL:-XXX/llava-onevision-qwen2-7b-ov}
export SIGLIP_CACHE_DIR=${SIGLIP_CACHE_DIR:-XXX/siglip-so400m-patch14-384}
OUT=${OUT:-XXX/outputs/sia_qge}
export MUSIC_AVQA_ROOT=${MUSIC_AVQA_ROOT:-XXX/MUSIC-AVQA}
AVQA_TSINGHUA_ROOT=${AVQA_TSINGHUA_ROOT:-XXX/AVQA-Tsinghua}
AVSD_ROOT=${AVSD_ROOT:-XXX/AVSD}
NGPU=${NGPU:-1}

case "${DATASET}" in
  music_avqa)    TASK=music_avqa_test ;;
  avqa_tsinghua) TASK=avqa_tsinghua_val
                 export AVQA_TSINGHUA_EVAL_JSON=${AVQA_TSINGHUA_EVAL_JSON:-${AVQA_TSINGHUA_ROOT}/val_eval.json}
                 [[ -f "${AVQA_TSINGHUA_EVAL_JSON}" ]] || python scripts/prepare_tsinghua_eval.py --root "${AVQA_TSINGHUA_ROOT}" --out "${AVQA_TSINGHUA_EVAL_JSON}" ;;
  avsd)          TASK=avsd_test
                 export AVSD_EVAL_JSON=${AVSD_EVAL_JSON:-${AVSD_ROOT}/annotations/avsd_official_test_multiturn.json}
                 export AVSD_COCO_GT=${AVSD_COCO_GT:-${AVSD_ROOT}/annotations/coco_version_test_gt.json}
                 [[ -f "${AVSD_EVAL_JSON}" ]] || python scripts/prepare_avsd_eval.py --root "${AVSD_ROOT}" --out "${AVSD_EVAL_JSON}" ;;
  *) echo "unknown dataset ${DATASET}" >&2; exit 1 ;;
esac

accelerate launch --num_processes "${NGPU}" -m lmms_eval \
  --model sia_qge \
  --model_args "pretrained=${MODEL},vision_adapter=${OUT}/stage1/vision_adapter,stage2_dir=${OUT}/stage2_${DATASET},n_rgb=4,n_mel=4" \
  --tasks "${TASK}" --batch_size 1 \
  --output_path "${OUT}/results/${DATASET}" --log_samples
