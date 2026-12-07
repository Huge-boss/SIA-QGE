"""Stage 2 -- QGE + LLM-LoRA instruction tuning on one AVQA dataset.

The SigLIP tower (with the frozen Stage-1 Mel adapter), the projector and the base LLM stay frozen. Trained: a fresh LLM
LoRA (r=32) and the QGE modules inside the LLM (layers 16 and 20).

    torchrun --nproc_per_node=N scripts/train_qge.py --model-path XXX/llava-onevision-qwen2-7b-ov \
        --vision-adapter XXX/out/stage1/vision_adapter --dataset music_avqa --data-root XXX/MUSIC-AVQA \
        --output-dir XXX/out/stage2_music
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader, DistributedSampler  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import get_cosine_schedule_with_warmup  # noqa: E402

from llava.model.builder import load_pretrained_model  # noqa: E402
from sia_qge import dist as D  # noqa: E402
from sia_qge.data import DATASETS, AVInstructionDataset, collate_instruction, load_items  # noqa: E402
from sia_qge.lora import attach_llm_lora, save_llm_lora  # noqa: E402
from sia_qge.qge import attach_qge, save_qge, unwrap  # noqa: E402
from sia_qge.sia import load_vision_adapter  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("sia_qge")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--vision-adapter", required=True, help="Stage-1 output: <stage1>/vision_adapter")
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--qge-layers", type=int, nargs="+", default=[16, 20])
    p.add_argument("--qge-inner", type=int, default=256)
    p.add_argument("--qge-heads", type=int, default=8)
    p.add_argument("--n-rgb", type=int, default=4)
    p.add_argument("--n-mel", type=int, default=4)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--max-samples", type=int, default=0, help="debug: subsample the training set (0 = all)")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    rank, world, device = D.setup()
    D.seed_everything(args.seed, rank)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path, torch_dtype=torch.bfloat16, device=device,
        overwrite_config={"tokenizer_model_max_length": args.max_length, "use_cache": False})
    model.to(device)
    model.requires_grad_(False)
    load_vision_adapter(model, args.vision_adapter)             # frozen Mel adapter; RGB bypasses it (asymmetric LoRA)
    model.set_av_layout(args.n_rgb, args.n_mel)
    if not args.no_grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model = attach_llm_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    attach_qge(peft_model, args.qge_layers, args.qge_inner, args.qge_heads, device=device)
    host = unwrap(peft_model)
    for p in host.qge.parameters():
        p.requires_grad = True
    params = [p for p in peft_model.parameters() if p.requires_grad]
    if rank == 0:
        n_lora = sum(p.numel() for n, p in peft_model.named_parameters() if p.requires_grad and "qge" not in n)
        log.info("trainable: LoRA %.1fM + QGE %.2fM", n_lora / 1e6, sum(p.numel() for p in host.qge.parameters()) / 1e6)

    items = load_items(args.dataset, args.data_root, args.max_samples, args.seed)
    log.info("%s training samples: %d", args.dataset, len(items))
    ds = AVInstructionDataset(items, tokenizer, image_processor, args.n_rgb, args.n_mel)
    sampler = DistributedSampler(ds, world, rank, shuffle=True, seed=args.seed) if world > 1 else None
    dl = DataLoader(ds, batch_size=1, shuffle=sampler is None, sampler=sampler, num_workers=args.num_workers,
                    collate_fn=collate_instruction)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total = steps_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(args.warmup_ratio * total), total)
    log.info("epochs=%d  optimizer steps=%d (grad_accum=%d, world=%d)", args.epochs, total, args.grad_accum, world)

    peft_model.train()
    host.get_vision_tower().eval()                              # no LoRA dropout in the frozen vision adapter
    t0, step = time.time(), 0
    for ep in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        bar = tqdm(dl, disable=rank != 0, desc=f"epoch {ep + 1}/{args.epochs}")
        run = 0.0
        for it, batch in enumerate(bar):
            host.set_av_layout(batch["layout"] if len(batch["layout"]) > 1 else batch["layout"][0])
            images = [x.to(device, torch.bfloat16) for x in batch["images"]]
            res = peft_model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device),
                             labels=batch["labels"].to(device), images=images, use_cache=False)
            (res.loss / args.grad_accum).backward()
            run += float(res.loss)
            if (it + 1) % args.grad_accum == 0 or it + 1 == len(dl):
                D.allreduce_grads(params, world)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if rank == 0:
                    bar.set_postfix(loss=f"{run / args.grad_accum:.4f}", lr=f"{sched.get_last_lr()[0]:.2e}")
                run = 0.0
        if rank == 0:
            save_llm_lora(peft_model, out / "lora_adapter")
            save_qge(peft_model, str(out / "qge.pt"))
            log.info("saved epoch %d (%.1f min)", ep + 1, (time.time() - t0) / 60)
    if rank == 0:
        json.dump({**vars(args), "n_train": len(items)}, open(out / "stage2_args.json", "w"), indent=2, default=str)
    D.barrier()


if __name__ == "__main__":
    main()
