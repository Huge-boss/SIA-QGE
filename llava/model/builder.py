import torch
from transformers import AutoTokenizer

from llava.model.language_model.llava_qwen import LlavaQwenConfig, LlavaQwenForCausalLM


def load_pretrained_model(model_path, device_map=None, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                          overwrite_config=None, device=None):
    """Load a LLaVA-OneVision (Qwen2) checkpoint. Returns ``(tokenizer, model, image_processor, context_len)``.

    ``model_path`` is a local LLaVA-OneVision-Qwen2 directory (e.g. ``XXX/llava-onevision-qwen2-7b-ov``). The SigLIP
    weights are read from ``$SIGLIP_CACHE_DIR`` if set, otherwise from the Hugging Face hub.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    cfg = LlavaQwenConfig.from_pretrained(model_path)
    for k, v in (overwrite_config or {}).items():
        setattr(cfg, k, v)
    kw = {"device_map": device_map} if device_map is not None else {}
    model = LlavaQwenForCausalLM.from_pretrained(model_path, config=cfg, low_cpu_mem_usage=True, torch_dtype=torch_dtype,
                                                 attn_implementation=attn_implementation, **kw)
    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        vision_tower.load_model(device_map=device_map)
    vision_tower.to(device=device or next(model.parameters()).device, dtype=torch_dtype)
    context_len = getattr(model.config, "max_position_embeddings", 32768)
    return tokenizer, model, vision_tower.image_processor, context_len
