"""LLM-side LoRA (Stage 2) restricted to the language model's linear layers."""

from __future__ import annotations

import json
from pathlib import Path

import torch

# Language-model linear layers only (SigLIP's q/k/v/out_proj and fc1/fc2 and the projector are *not* matched).
LLM_LORA_REGEX = r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def attach_llm_lora(model, r: int = 32, alpha: int = 16, dropout: float = 0.05):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=LLM_LORA_REGEX)
    peft_model = get_peft_model(model, cfg)
    # the (frozen) vision LoRA of Stage 1 is nested inside the tower -> make sure it stays frozen
    for n, p in peft_model.named_parameters():
        if "vision_tower" in n:
            p.requires_grad = False
    return peft_model


def llm_lora_state(peft_model) -> dict[str, torch.Tensor]:
    from peft.utils import get_peft_model_state_dict

    sd = get_peft_model_state_dict(peft_model)
    return {k: v.detach().cpu() for k, v in sd.items() if "vision_tower" not in k}


def save_llm_lora(peft_model, out_dir: str | Path) -> None:
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    peft_model.peft_config["default"].save_pretrained(str(out))
    save_file({k: v.contiguous() for k, v in llm_lora_state(peft_model).items()}, str(out / "adapter_model.safetensors"))


def load_llm_lora(model, adapter_dir: str | Path, merge: bool = True):
    """Attach an adapter saved by :func:`save_llm_lora` (frozen). Returns the PEFT-wrapped model.

    With ``merge=True`` the LoRA deltas are folded into the *language-model* weights only. ``merge_and_unload()`` must
    not be used here: it would also merge the (separate) Stage-1 vision adapter that is nested in the SigLIP tower and
    thereby destroy the asymmetric RGB/Mel behaviour.
    """
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer

    cfg = json.load(open(Path(adapter_dir) / "adapter_config.json"))
    assert cfg.get("target_modules") == LLM_LORA_REGEX, "unexpected LoRA target modules"
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    if merge:
        host = peft_model.get_base_model()
        for m in host.get_model().layers.modules():
            if isinstance(m, LoraLayer):
                m.merge()
    return peft_model
