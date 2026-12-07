# SIA-QGE

Official code of **SIA-QGE: Audio-to-Vision Token Alignment with Question-Guided Enhancement for Audio-Visual Video-LLMs**.

SIA-QGE is a shared visual-pathway framework built on LLaVA-OneVision (Qwen2-7B + SigLIP). Log-Mel spectrograms are rendered as images
and pass through the same SigLIP encoder and projector as the RGB frames, so no separate audio encoder is needed. Each video is
represented by **4 RGB frames and 4 Mel tiles**.

* **SIA (Spectrogram Implicit Alignment)** -- an asymmetric vision LoRA (r=64) aligns the Mel pathway to the frozen visual pathway with the
  attention-response loss `L_attn` and the post-projection moment-matching loss `L_stat`; `L_SIA = λ L_attn + β L_stat` (λ=1.0, β=0.01).
  The projector and the LLM stay frozen.
* **QGE (Question-Guided Enhancement)** -- a question-conditioned residual write-back head inside the LLM, trained jointly with an LLM LoRA
  (r=32) on top of the frozen SIA adapter.

```
sia_qge/    sia.py (L_attn, L_stat) | qge.py | lora.py | mel.py | video.py | prompts.py | chat.py | data.py | config.py
llava/      LLaVA-OneVision (Qwen2 + SigLIP) with the Mel/RGB token layout
lmms_eval/  evaluation: model `sia_qge` and tasks music_avqa_test, avqa_tsinghua_val, avsd_test
scripts/    train_sia.py (Stage 1) | train_qge.py (Stage 2) | prepare_*_eval.py | run_stage1.sh | run_stage2.sh | run_eval.sh
```

## Setup

```bash
pip install -r requirements.txt      # ffmpeg must be on PATH; Java is needed for the AVSD CIDEr tokenizer
export SIGLIP_CACHE_DIR=XXX/siglip-so400m-patch14-384
```

Paths in the scripts are `XXX` placeholders; set them through the environment variables used in `scripts/run_*.sh`
(`MODEL`, `MUSIC_AVQA_ROOT`, `AVQA_TSINGHUA_ROOT`, `AVSD_ROOT`, `OUT`, `NGPU`).

```
MUSIC-AVQA/      data/json_update/{avqa-train,avqa-test}.json   videos/<video_id>.mp4
AVQA-Tsinghua/   annotations/{train_qa_instruct,val_qa,from_vid_to_video_name}.json   videos/<name>.mp4
AVSD/            annotations/{avsd_train_instruct,mock_test_set4DSTC10-AVSD_from_DSTC7_singref,coco_version_test_gt}.json
                 videos_extract/Charades_v1_480/<id>.mp4   videos_extract_test/Charades_vu17_test/<id>.mp4
```

## Training and evaluation

```bash
bash scripts/run_stage1.sh                  # Stage 1: SIA on unlabeled MUSIC-AVQA videos (5 epochs)
bash scripts/run_stage2.sh music_avqa       # Stage 2: QGE + LLM LoRA (1 epoch); also: avqa_tsinghua, avsd
bash scripts/run_eval.sh music_avqa         # MUSIC-AVQA accuracy; also: avqa_tsinghua (accuracy), avsd (CIDEr)
```

| | Stage 1 (SIA) | Stage 2 (QGE) |
|---|---|---|
| Trainable | vision LoRA, r=64 | QGE head + LLM LoRA, r=32 |
| Frozen | projector W, LLM | SigLIP, SIA adapter, W, LLM backbone |
| Epochs | 5 | 1 |
| Loss | `λ L_attn + β L_stat`, λ=1.0, β=0.01 | answer cross-entropy |
| Input | 4 Mel tiles | 4 RGB frames + 4 Mel tiles |

Mel spectrograms: 128 Mel bins, log-compressed, replicated to three channels and resized to the SigLIP input resolution.

## License
Apache-2.0. `llava/` and `lmms_eval/` are derived from LLaVA-NeXT and lmms-eval.
