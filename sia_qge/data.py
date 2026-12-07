"""Datasets for Stage-1 (SIA, unlabeled videos) and Stage-2 (QGE + LLM-LoRA instruction tuning)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from llava.constants import DEFAULT_IMAGE_TOKEN, IGNORE_INDEX
from sia_qge import prompts
from sia_qge.chat import preprocess_qwen
from sia_qge.mel import video_to_mel_tiles
from sia_qge.video import sample_rgb_frames

DATASETS = ("music_avqa", "avqa_tsinghua", "avsd")


# ----------------------------------------------------------------------------------------------------------------------
# Raw annotation loading. Directory layouts (``XXX`` = your data root):
#   MUSIC-AVQA   XXX/MUSIC-AVQA/{data/json_update/avqa-train.json, videos/<video_id>.mp4}
#   AVQA (Tsinghua)  XXX/AVQA-Tsinghua/{annotations/{train_qa_instruct,from_vid_to_video_name}.json, videos/<name>.mp4}
#   AVSD         XXX/AVSD/{annotations/avsd_train_instruct.json, videos_extract/Charades_v1_480/<id>.mp4}
# ----------------------------------------------------------------------------------------------------------------------
def _music_items(root: Path) -> list[dict]:
    rows = json.load(open(root / "data" / "json_update" / "avqa-train.json"))
    items = []
    for r in rows:
        p = root / "videos" / f"{r['video_id']}.mp4"
        if p.exists():
            conv = [{"from": "human", "value": f"{DEFAULT_IMAGE_TOKEN}\n{prompts.music_prompt(r)}"},
                    {"from": "gpt", "value": prompts.music_answer(r)}]
            items.append({"path": str(p), "conv": conv, "source": "music_avqa", "video_key": str(r["video_id"])})
    return items


def _tsinghua_items(root: Path) -> list[dict]:
    rows = json.load(open(root / "annotations" / "train_qa_instruct.json"))
    name_map = json.load(open(root / "annotations" / "from_vid_to_video_name.json"))
    items = []
    for r in rows:
        vid = str(r["video"])
        fn = name_map.get(vid, vid if vid.endswith(".mp4") else f"{vid}.mp4")
        p = root / "videos" / Path(fn).name
        if p.exists():
            items.append({"path": str(p), "conv": r["conversations"], "source": "avqa_tsinghua", "video_key": vid})
    return items


def _avsd_items(root: Path) -> list[dict]:
    rows = json.load(open(root / "annotations" / "avsd_train_instruct.json"))
    vdir = root / "videos_extract" / "Charades_v1_480"
    items = []
    for r in rows:
        name = Path(str(r["video"])).name
        p = vdir / (name if name.endswith(".mp4") else f"{name}.mp4")
        if not p.exists():
            continue
        conv = prompts.truncate_avsd_training_dialog(r["conversations"])
        if conv:
            conv[0] = {"from": "human", "value": f"{DEFAULT_IMAGE_TOKEN}\n{conv[0]['value']}"}
            items.append({"path": str(p), "conv": conv, "source": "avsd", "video_key": name})
    return items


_LOADERS = {"music_avqa": _music_items, "avqa_tsinghua": _tsinghua_items, "avsd": _avsd_items}


def load_items(dataset: str, root: str | Path, max_samples: int = 0, seed: int = 42) -> list[dict]:
    items = _LOADERS[dataset](Path(root))
    if max_samples > 0 and len(items) > max_samples:
        items = random.Random(seed).sample(items, max_samples)
    return items


def unlabeled_music_videos(root: str | Path) -> list[dict]:
    """Stage 1 data of the paper: all (unlabeled) MUSIC-AVQA videos -- no questions/answers are used."""
    return [{"path": str(p), "source": "music_avqa"} for p in sorted((Path(root) / "videos").glob("*.mp4"))]


def unique_videos(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for it in items:
        if it["video_key"] not in seen:
            seen.add(it["video_key"])
            out.append({"path": it["path"], "source": it["source"]})
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------------------------------------------------
class MelVideoDataset(Dataset):
    """Stage 1: unlabeled videos -> Mel tiles only (no labels, no questions)."""

    def __init__(self, videos: list[dict], n_tiles: int = 4):
        self.videos, self.n_tiles = videos, n_tiles

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, i):
        return {"path": self.videos[i]["path"], "mels": video_to_mel_tiles(self.videos[i]["path"], self.n_tiles)}


class AVInstructionDataset(Dataset):
    """Stage 2: ``n_rgb`` RGB frames + ``n_mel`` Mel tiles of one video + a (multi-turn) conversation."""

    def __init__(self, items: list[dict], tokenizer, image_processor, n_rgb: int = 4, n_mel: int = 4):
        self.items, self.tokenizer, self.image_processor = items, tokenizer, image_processor
        self.n_rgb, self.n_mel = n_rgb, n_mel

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        rgb = sample_rgb_frames(it["path"], self.n_rgb)
        mel = video_to_mel_tiles(it["path"], self.n_mel)
        pixel = self.image_processor.preprocess(rgb + mel, return_tensors="pt")["pixel_values"]
        input_ids, labels = preprocess_qwen(it["conv"], self.tokenizer)
        return {"input_ids": input_ids, "labels": labels, "images": pixel, "n_rgb": len(rgb), "n_mel": len(mel)}


def collate_instruction(batch: list[dict]) -> dict:
    """Right-pad ``input_ids``/``labels``; keep the per-sample frame tensors in a list."""
    max_len = max(b["input_ids"].numel() for b in batch)
    ids, labs, att = [], [], []
    for b in batch:
        n = max_len - b["input_ids"].numel()
        ids.append(torch.cat([b["input_ids"], torch.zeros(n, dtype=torch.long)]))
        labs.append(torch.cat([b["labels"], torch.full((n,), IGNORE_INDEX, dtype=torch.long)]))
        att.append(torch.cat([torch.ones(b["input_ids"].numel(), dtype=torch.long), torch.zeros(n, dtype=torch.long)]))
    return {"input_ids": torch.stack(ids), "labels": torch.stack(labs), "attention_mask": torch.stack(att),
            "images": [b["images"] for b in batch], "layout": [(b["n_rgb"], b["n_mel"]) for b in batch]}
