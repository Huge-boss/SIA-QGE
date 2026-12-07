"""Stage 1 -- Spectrogram-as-Image Alignment (SIA).

Trains only the vision-side LoRA (SigLIP, r=64) on Mel tiles of unlabeled videos; the frozen RGB path provides the
dataset-mean video prototypes. Losses: ``lambda * L_attn + beta * L_stat`` (see ``sia_qge/sia.py``).

    torchrun --nproc_per_node=N scripts/train_sia.py --model-path XXX/llava-onevision-qwen2-7b-ov \
        --data music_unlabeled=XXX/MUSIC-AVQA --output-dir XXX/out/stage1
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader, DistributedSampler  # noqa: E402
from tqdm import tqdm  # noqa: E402

from llava.model.builder import load_pretrained_model  # noqa: E402
from sia_qge import dist as D  # noqa: E402
from sia_qge import sia  # noqa: E402
from sia_qge.data import MelVideoDataset, load_items, unique_videos, unlabeled_music_videos  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("sia_qge")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True, help="LLaVA-OneVision-Qwen2 checkpoint (XXX/llava-onevision-qwen2-7b-ov)")
    p.add_argument("--data", nargs="+", required=True, metavar="NAME=ROOT",
                   help="unlabeled videos for alignment. Paper setting: music_unlabeled=XXX/MUSIC-AVQA (all ~9.3k videos of "
                        "the dataset, no labels). Also accepted: music_avqa / avqa_tsinghua / avsd (unique train-split videos)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.01, help="weight of L_stat")
    p.add_argument("--lam", type=float, default=1.0, help="weight of L_attn")
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--n-mel", type=int, default=4, help="Mel tiles per video (1 s each)")
    p.add_argument("--ref-videos", type=int, default=32)
    p.add_argument("--ref-frames", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=1, help="videos per GPU per step")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-videos-per-dataset", type=int, default=0,
                   help="debug: sample at most this many videos (seeded) per dataset; 0 = use all (paper setting)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    rank, world, device = D.setup()
    D.seed_everything(args.seed, rank)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    videos = []
    for spec in args.data:
        name, root = spec.split("=", 1)
        vids = unlabeled_music_videos(root) if name == "music_unlabeled" else sorted(unique_videos(load_items(name, root)), key=lambda v: v["path"])
        if args.max_videos_per_dataset > 0 and len(vids) > args.max_videos_per_dataset:
            vids = random.Random(args.seed).sample(vids, args.max_videos_per_dataset)
        log.info("%s: %d videos", name, len(vids))
        videos += vids
    log.info("Stage-1 videos: %d", len(videos))

    tokenizer, model, image_processor, _ = load_pretrained_model(args.model_path, torch_dtype=torch.bfloat16)
    # only vision tower + projector are needed in Stage 1 -> drop the LLM
    tower, proj = model.get_vision_tower().to(device), model.get_model().mm_projector.to(device)
    proj.requires_grad_(False)
    model.get_model().layers = None
    model.lm_head = None
    torch.cuda.empty_cache()

    # ---- reference video statistics from the frozen RGB path (computed once, on rank 0, then broadcast via file)
    ref_path = out / "reference_stats.pt"
    if rank == 0 and not ref_path.exists():
        stats = sia.compute_reference_stats(model, image_processor, videos, device, args.ref_frames, args.ref_videos)
        torch.save(stats, ref_path)
    D.barrier()
    ref = torch.load(ref_path, map_location="cpu", weights_only=True)
    v_ref = [v.to(device) for v in ref["v_ref"]]
    mu_ref, sigma_ref = ref["token_mean"].to(device), ref["token_std"].to(device)

    # ---- vision LoRA + capture hooks (hooks must be registered *after* the LoRA wrapping)
    peft_vision = sia.attach_vision_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    cap = sia.QKVCapture(peft_vision)
    params = [p for p in peft_vision.parameters() if p.requires_grad]
    log.info("trainable LoRA params: %.2fM", sum(p.numel() for p in params) / 1e6)
    opt = torch.optim.AdamW(params, lr=args.lr)  # constant lr, no scheduler / clipping

    ds = MelVideoDataset(videos, args.n_mel)
    sampler = DistributedSampler(ds, world, rank, shuffle=True, seed=args.seed) if world > 1 else None
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                    num_workers=args.num_workers, collate_fn=lambda b: b, drop_last=False)
    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total = steps_per_epoch * args.epochs
    log.info("epochs=%d  steps/epoch=%d  total=%d", args.epochs, steps_per_epoch, total)

    peft_vision.train()
    t0, step = time.time(), 0
    for ep in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        bar = tqdm(dl, disable=rank != 0, desc=f"epoch {ep + 1}/{args.epochs}")
        for it, batch in enumerate(bar):
            la_sum = ls_sum = 0.0
            for sample in batch:
                pixel = image_processor.preprocess(sample["mels"], return_tensors="pt")["pixel_values"].to(device, torch.bfloat16)
                cap.clear()
                feats = tower(pixel)                                # [n, 729, 1152], graph through SigLIP + LoRA
                l_attn = sia.attention_response_loss(cap.pop(), v_ref)
                tokens = proj(feats).flatten(0, 1)                  # projected Mel tokens of the video
                l_stat = sia.stat_loss(tokens, mu_ref, sigma_ref)
                loss = (args.lam * l_attn + args.beta * l_stat) / (len(batch) * args.grad_accum)
                loss.backward()
                la_sum += float(l_attn) / len(batch)
                ls_sum += float(l_stat) / len(batch)
            if (it + 1) % args.grad_accum == 0 or it + 1 == len(dl):
                D.allreduce_grads(params, world)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if rank == 0:
                bar.set_postfix(L_attn=f"{la_sum:.4f}", L_stat=f"{ls_sum:.4f}")
        if rank == 0:
            peft_vision.save_pretrained(str(out / "vision_adapter"))
            log.info("saved epoch %d (%.1f min)", ep + 1, (time.time() - t0) / 60)
    if rank == 0:
        json.dump({**vars(args), "n_videos": len(videos)}, open(out / "stage1_args.json", "w"), indent=2, default=str)
    D.barrier()


if __name__ == "__main__":
    main()
