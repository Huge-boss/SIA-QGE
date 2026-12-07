# SIA-QGE

Code for **SIA-QGE**: Spectrogram-as-Image Alignment (SIA) and Question-Guided Enhancement (QGE) on top of
LLaVA-OneVision-Qwen2-7B, for audio-visual question answering. Every video is fed to the LLM as
`n_rgb` RGB frames followed by `n_mel` Mel-spectrogram tiles that are rendered as images and go through the *same* frozen
SigLIP tower and projector.

| Stage | What is trained | Script |
|---|---|---|
| 1. **SIA** | vision-side LoRA (SigLIP, r=64) on Mel tiles; projector and LLM frozen. `L = λ·L_attn + β·L_stat` | `scripts/train_sia.py` |
| 2. **QGE + LLM-LoRA** | fresh LLM LoRA (r=32) and the QGE modules (after LLM layers 16 and 20); everything else frozen | `scripts/train_qge.py` |
| Eval | lmms-eval task wrappers for MUSIC-AVQA, AVQA (Tsinghua) and AVSD | `lmms_eval/models/sia_qge.py` |

```
sia_qge/        core logic: sia.py (L_attn / L_stat), qge.py, lora.py, mel.py, video.py, prompts.py, chat.py, data.py
llava/          pruned LLaVA-NeXT fork (Qwen2 + SigLIP only); llava_arch.py contains the A/V token layout + QGE spans
lmms_eval/      vendored lmms-eval with a single model (`sia_qge`) and the three tasks
scripts/        train_sia.py, train_qge.py, prepare_*_eval.py, run_stage1.sh, run_stage2.sh, run_eval.sh
```

## Setup

```bash
pip install -r requirements.txt            # + ffmpeg on PATH, Java for the AVSD CIDEr tokenizer
export SIGLIP_CACHE_DIR=XXX/siglip-so400m-patch14-384   # local SigLIP weights (otherwise google/siglip-so400m-patch14-384)
```
All paths in the scripts are `XXX` placeholders -- override them through the environment variables used in
`scripts/run_*.sh` (`MODEL`, `MUSIC_AVQA_ROOT`, `AVQA_TSINGHUA_ROOT`, `AVSD_ROOT`, `OUT`, `NGPU`).

Expected data layout:
```
MUSIC-AVQA/      data/json_update/{avqa-train,avqa-test}.json   videos/<video_id>.mp4
AVQA-Tsinghua/   annotations/{train_qa_instruct,val_qa,from_vid_to_video_name}.json   videos/<name>.mp4
AVSD/            annotations/{avsd_train_instruct,mock_test_set4DSTC10-AVSD_from_DSTC7_singref,coco_version_test_gt}.json
                 videos_extract/Charades_v1_480/<id>.mp4   videos_extract_test/Charades_vu17_test/<id>.mp4
```

## Reproduce

```bash
bash scripts/run_stage1.sh                       # Stage 1, 5 epochs  -> $OUT/stage1/vision_adapter
for d in music_avqa avqa_tsinghua avsd; do       # Stage 2, 1 epoch each -> $OUT/stage2_$d/{lora_adapter,qge.pt}
  bash scripts/run_stage2.sh $d
done
for d in music_avqa avqa_tsinghua avsd; do bash scripts/run_eval.sh $d; done
```

## Settings (single source of truth: the defaults of the scripts)

| | value |
|---|---|
| Frames | 4 RGB (uniform) + 4 Mel tiles (1 s each, from t=0), 384x384, 2x2 pooled to 196 tokens/frame |
| Stage 1 | 5 epochs, AdamW lr 2e-5 (constant), λ_attn=1, β=0.01, vision LoRA r=64 / α=128 / dropout 0.05 (q,k,v,out_proj,fc1,fc2 of SigLIP), reference prototypes from 32 RGB videos x 8 frames; data = all unlabeled MUSIC-AVQA videos (paper: ~9.3k), no QA labels |
| Stage 2 | 1 epoch, AdamW lr 1e-4, cosine schedule with 3 % warm-up, effective batch 16, LLM LoRA r=32 / α=16 / dropout 0.05 on q,k,v,o,gate,up,down of the LLM, QGE on layers 16 and 20 (inner dim 256, 8 heads), bf16 |
| Asymmetric LoRA | the Stage-1 adapter is applied to Mel tiles only; RGB frames bypass it |
| Decoding | greedy, bf16; MUSIC strict normalised exact match, Tsinghua option letter, AVSD CIDEr (official COCO-format GT) |

## Things to be aware of (where code and paper text can differ)

1. **Numbers.** The released defaults are the paper configuration (4 RGB + 4 Mel). Table numbers were produced with
   several internal runs (some with other frame counts / warm starts), so re-run this code to obtain a consistent set.
2. **Epochs.** The paper text does not state them; the code uses Stage 1 = 5 epochs and Stage 2 = 1 epoch (as in the rebuttal).
3. **Stage-1 data.** As in the paper, SIA only sees *unlabeled MUSIC-AVQA videos* (all 9,288 videos in `videos/`; the paper quotes ~9,277);
   Tsinghua AVQA and AVSD are therefore out-of-domain for SIA. Stage 1 starts from a fresh LoRA and is the most expensive part
   (9.3k videos x 5 epochs; use `--max-videos-per-dataset` only for debugging).
4. **L_attn.** The video key/value prototype consists of one token per layer (dataset mean of RGB K/V), hence the softmax is
   trivial and the target is the prototype value; this is exactly what `Attn(Q_m, K_m, V_m)` against it evaluates to (computed with SDPA over all layers and all Mel tiles).
5. **L_stat.** L1 distance of the per-channel mean and std of the projected Mel tokens to the average RGB statistics.
6. **QGE.** Frame-level, question-conditioned bidirectional RGB<->Mel cross attention applied after LLM layers 16 and 20: the mean hidden state of
   the question tokens (only the question, up to the first `<|im_end|>`, never the answer) is concatenated to the keys/values, the update is gated by a
   question-dependent `α(q)=σ(w^T q + b)` (b initialised to -4) and the up-projections are zero-initialised (training starts from the unmodified model).
   This is the QGE module that produced the reported runs. It is **not** a literal transcription of Eq. (6) (`CrossAttn(Q=T_q,K=V=F_av)` + LN + MLP + learnable γ),
   and it is **not** identical to the Q-Bind / LocalBind modules in `AVQA-agent/experiments` (those are Qwen2.5-Omni modules at layer 14 that rely on
   Omni's time stamps / hard +-2 s windows, which do not exist in the LLaVA-OV token layout).
7. **Prompts.** Train and test prompts are defined once in `sia_qge/prompts.py` / `sia_qge/chat.py` (MUSIC: question + candidate-list instruction;
   Tsinghua: multiple choice with the option letter; AVSD: multi-turn chat, last 4 history pairs + current question, no extra instruction).
8. **Mel tiles** cover the first `n_mel` seconds of the audio track (a prefix), identical in train and test.
9. **LoRA scope.** The LLM LoRA is restricted by regex to the language model so that it never touches the SigLIP LoRA/Projector.
   For inference the LLM LoRA is merged manually; do not call `merge_and_unload()` (it would also merge the vision adapter).
10. **Evaluation** is strict: no GT-in-prediction shortcuts, no candidate re-ranking and no spatial post-processing.
    The Tsinghua val set is the 16,799 questions of `val_qa.json` whose video exists locally (`scripts/prepare_tsinghua_eval.py`).

## License
Apache-2.0 (see `LICENSE`); `llava/` and `lmms_eval/` are derived from LLaVA-NeXT and lmms-eval.
