"""Spectrogram-as-Image Alignment (SIA), Stage 1.

Only the vision-side LoRA of the shared SigLIP tower is trained (the projector ``W`` and the whole LLM stay frozen).
Mel tiles go through ``SigLIP + asymmetric LoRA -> W``; the frozen RGB path is the teacher. Two losses are used:

* ``L_attn`` -- attention-response alignment. For every SigLIP layer the self-attention output of the Mel tile,
  ``Attn(Q_m, K_m, V_m)``, is pulled towards the response the same queries obtain from a *video* key/value prototype
  ``(K_v, V_v)`` (the dataset mean over reference RGB videos). With a single prototype token the softmax is trivially 1,
  so the target is simply the prototype value ``V_v`` and ``L_attn = mean_l || Attn(Q_m,K_m,V_m) - V_v^(l) ||^2``.
* ``L_stat`` -- first/second-order statistics of the *projected* tokens: ``|| mu_m - mu_v ||_1 + || sigma_m - sigma_v ||_1``
  where ``mu``/``sigma`` are the per-channel mean/std over all tokens of the video (Mel tiles of one clip vs. the average
  over reference RGB videos).

Total: ``L = lambda * L_attn + beta * L_stat`` (``lambda = 1``, ``beta = 0.01``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from sia_qge.video import sample_rgb_frames

logger = logging.getLogger("sia_qge")

LORA_LEAVES = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")


# ----------------------------------------------------------------------------------------------------------------------
# vision LoRA
# ----------------------------------------------------------------------------------------------------------------------
def attach_vision_lora(model, r: int = 64, alpha: int = 128, dropout: float = 0.05, init: str | Path | None = None):
    """Wrap the SigLIP model of ``model.get_vision_tower()`` with a PEFT LoRA (or continue from ``init``)."""
    from peft import LoraConfig, PeftModel, get_peft_model

    tower = model.get_vision_tower()
    inner = tower.vision_tower
    if init is not None and Path(init).is_dir():
        peft_vision = PeftModel.from_pretrained(inner, str(init), is_trainable=True)
    else:
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none", target_modules=list(LORA_LEAVES))
        peft_vision = get_peft_model(inner, cfg)
    tower.vision_tower = peft_vision
    for n, p in peft_vision.named_parameters():
        p.requires_grad = "lora_" in n
    return peft_vision


def load_vision_adapter(model, path: str | Path):
    """Attach a trained Stage-1 adapter (frozen) to ``model``'s SigLIP tower."""
    from peft import PeftModel

    tower = model.get_vision_tower()
    tower.vision_tower = PeftModel.from_pretrained(tower.vision_tower, str(path), is_trainable=False)
    return tower.vision_tower


# ----------------------------------------------------------------------------------------------------------------------
# Q/K/V capture + attention-response loss
# ----------------------------------------------------------------------------------------------------------------------
def _attn_modules(vision_model):
    base = vision_model.get_base_model() if hasattr(vision_model, "get_base_model") else vision_model
    return [m for n, m in base.named_modules() if n.endswith("self_attn") and hasattr(m, "q_proj")]


class QKVCapture:
    """Forward hooks on every SigLIP self-attention block collecting the outputs of ``q/k/v_proj``."""

    def __init__(self, vision_model):
        self.mods = _attn_modules(vision_model)
        self.records: list[dict] = [dict() for _ in self.mods]
        self.handles = []
        for i, m in enumerate(self.mods):
            for key in ("q", "k", "v"):
                proj = getattr(m, f"{key}_proj")
                self.handles.append(proj.register_forward_hook(self._hook(i, key)))

    def _hook(self, i, key):
        def fn(_m, _inp, out):
            self.records[i][key] = out

        return fn

    def clear(self):
        self.records = [dict() for _ in self.mods]

    def pop(self):
        out = [dict(r, heads=m.num_heads) for r, m in zip(self.records, self.mods)]
        self.clear()
        return out

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def attention_response_loss(records: list[dict], v_ref: list[torch.Tensor]) -> torch.Tensor:
    """``mean_l mean( (Attn(Q,K,V)_l - V_ref_l)^2 )`` over the captured Mel tiles."""
    losses = []
    for rec, vr in zip(records, v_ref):
        q, k, v = rec["q"], rec["k"], rec["v"]
        b, n, d = q.shape
        h = rec["heads"]
        split = lambda x: x.view(b, n, h, d // h).transpose(1, 2)  # noqa: E731
        out = F.scaled_dot_product_attention(split(q), split(k), split(v)).transpose(1, 2).reshape(b, n, d)
        losses.append((out.float() - vr.to(out.device, torch.float32)).pow(2).mean())
    return torch.stack(losses).mean()


def stat_loss(tokens: torch.Tensor, mu_ref: torch.Tensor, sigma_ref: torch.Tensor) -> torch.Tensor:
    """L1 between per-channel mean/std of ``tokens [N, D]`` and the reference video statistics."""
    t = tokens.float()
    return (t.mean(0) - mu_ref).abs().mean() + (t.std(0, unbiased=False) - sigma_ref).abs().mean()


# ----------------------------------------------------------------------------------------------------------------------
# reference (video-teacher) statistics from the frozen RGB path
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def compute_reference_stats(model, image_processor, videos: list[dict], device, ref_frames: int = 8, ref_videos: int = 32):
    """Dataset-mean video prototypes from the *frozen* SigLIP RGB path (run before attaching the LoRA).

    Returns ``{"v_ref": [D_l tensors, one per layer], "token_mean": [D], "token_std": [D]}``.
    """
    tower = model.get_vision_tower()
    cap = QKVCapture(tower.vision_tower)
    proj = model.get_model().mm_projector
    v_sum, n_v, means, stds = None, 0, [], []
    for vid in tqdm(videos[:ref_videos], desc="reference video stats"):
        frames = sample_rgb_frames(vid["path"], ref_frames)
        pixel = image_processor.preprocess(frames, return_tensors="pt")["pixel_values"].to(device, torch.bfloat16)
        toks = []
        for i in range(0, pixel.shape[0], 2):
            cap.clear()
            feats = tower(pixel[i : i + 2])
            recs = cap.pop()
            vs = [r["v"].float().mean(dim=(0, 1)).cpu() for r in recs]
            v_sum = vs if v_sum is None else [a + b for a, b in zip(v_sum, vs)]
            n_v += 1
            toks.append(proj(feats).flatten(0, 1).float())
        toks = torch.cat(toks)
        means.append(toks.mean(0).cpu())
        stds.append(toks.std(0, unbiased=False).cpu())
    cap.remove()
    return {
        "v_ref": [s / n_v for s in v_sum],
        "token_mean": torch.stack(means).mean(0),
        "token_std": torch.stack(stds).mean(0),
        "n_videos": len(means),
    }
