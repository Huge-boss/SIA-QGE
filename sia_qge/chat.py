"""Qwen2 (ChatML) prompt / label construction shared by Stage-2 training and evaluation."""

from __future__ import annotations

import copy

import torch

from llava.constants import DEFAULT_IMAGE_TOKEN, IGNORE_INDEX, IMAGE_TOKEN_INDEX

SYSTEM_MESSAGE = "You are a helpful assistant."


def eval_prompt(turns: list[dict[str, str]], n_image_tokens: int = 1) -> str:
    """ChatML prompt ending with the open assistant turn. ``turns`` is a list of ``human``/``gpt`` dicts; the
    ``<image>`` placeholder is put in front of the first human turn."""
    role = {"human": "user", "gpt": "assistant"}
    out = f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n"
    for i, t in enumerate(turns):
        text = t["value"]
        if i == 0 and t["from"] == "human" and DEFAULT_IMAGE_TOKEN not in text:
            text = f"{DEFAULT_IMAGE_TOKEN * n_image_tokens}\n{text}"
        out += f"<|im_start|>{role[t['from']]}\n{text}<|im_end|>\n"
    return out + "<|im_start|>assistant\n"


def preprocess_qwen(conv: list[dict[str, str]], tokenizer):
    """Tokenise one conversation (``[{'from': 'human'|'gpt', 'value': ...}, ...]``); loss only on assistant turns
    (plus the structural ``\\n`` / ``<|im_start|>`` / ``<|im_end|>`` tokens, as in LLaVA-NeXT).

    The first human turn must contain ``<image>`` which is mapped to ``IMAGE_TOKEN_INDEX``.
    """
    roles = {"human": "user", "gpt": "assistant"}
    tokenizer = copy.deepcopy(tokenizer)
    tokenizer.add_tokens([DEFAULT_IMAGE_TOKEN], special_tokens=True)
    image_id = tokenizer.convert_tokens_to_ids(DEFAULT_IMAGE_TOKEN)
    im_start, im_end = tokenizer.convert_tokens_to_ids("<|im_start|>"), tokenizer.convert_tokens_to_ids("<|im_end|>")
    keep = {198, im_start, im_end}
    tokenizer.chat_template = (
        "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + "
        "'<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    ids = tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM_MESSAGE}])
    labels = [IGNORE_INDEX] * len(ids)
    for turn in conv:
        role = roles[turn["from"]]
        enc = tokenizer.apply_chat_template([{"role": role, "content": turn["value"]}])
        ids += enc
        labels += [IGNORE_INDEX] * len(enc) if role == "user" else enc
    for i, t in enumerate(ids):
        if t in keep:
            labels[i] = t
        if t == image_id:
            ids[i] = IMAGE_TOKEN_INDEX
    return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
