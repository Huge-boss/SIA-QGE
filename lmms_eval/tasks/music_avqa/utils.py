"""MUSIC-AVQA evaluation (strict closed-set exact match, no post-hoc rules)."""

from __future__ import annotations

import ast
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from sia_qge.prompts import music_answer, music_prompt

MUSIC_AVQA_ROOT = Path(os.getenv("MUSIC_AVQA_ROOT", "XXX/MUSIC-AVQA"))  # set MUSIC_AVQA_ROOT
VIDEO_DIR = MUSIC_AVQA_ROOT / "videos"


def _parse_type_field(raw: str | list) -> tuple[str, str]:
    if isinstance(raw, list):
        parts = raw
    else:
        try:
            parts = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            parts = [raw]
    modality = parts[0] if len(parts) > 0 else "Unknown"
    qtype = parts[1] if len(parts) > 1 else "Unknown"
    return modality, qtype


def _answer_field(doc: dict) -> str:
    return music_answer(doc)


def music_avqa_doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    video_id = doc["video_id"]
    video_path = VIDEO_DIR / f"{video_id}.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"MUSIC-AVQA video missing: {video_path}")
    return [str(video_path)]


def music_avqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    # identical to the Stage-2 training prompt (sia_qge.prompts.music_prompt)
    return music_prompt(doc)


def music_avqa_doc_to_target(doc):
    return _answer_field(doc)


def _normalize(text: str) -> str:
    text = text.lower().strip().replace("_", " ")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def music_avqa_process_results(doc, result):
    """Strict scoring: the (first line of the) generated text must equal the ground-truth answer after
    lower-casing and punctuation removal. No substring / candidate-matching / spatial post-processing."""
    gt = _answer_field(doc)
    pred_raw = result[0] if isinstance(result, (list, tuple)) else result
    first_line = str(pred_raw).strip().split("\n")[0]
    score = 1.0 if _normalize(first_line) == _normalize(gt) else 0.0
    modality, qtype = _parse_type_field(doc.get("type", "[]"))
    return {
        "music_avqa_accuracy": {
            "overall": score,
            "modality": modality,
            "question_type": qtype,
            "video_id": doc.get("video_id", ""),
            "gt": gt,
            "pred": first_line.strip(),
        }
    }


def _group_accuracy(items: list[dict], key: str) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        group = item[key]
        totals[group] += item["overall"]
        counts[group] += 1
    return {k: round(totals[k] / counts[k], 5) for k in sorted(counts)}


# Paper-style MUSIC-AVQA cells (modality × question type), matching common tables
# (Audio: Count/Comp; Visual: Count/Local; AV: Exist/Count/Local/Comp/Temp).
_PAPER_CELLS = (
    ("Audio", "Counting"),
    ("Audio", "Comparative"),
    ("Visual", "Counting"),
    ("Visual", "Location"),
    ("Audio-Visual", "Existential"),
    ("Audio-Visual", "Counting"),
    ("Audio-Visual", "Location"),
    ("Audio-Visual", "Comparative"),
    ("Audio-Visual", "Temporal"),
)

_QTYPE_SHORT = {
    "Counting": "Count",
    "Comparative": "Comp",
    "Location": "Local",
    "Existential": "Exist",
    "Temporal": "Temp",
}


def _cross_modality_qtype(items: list[dict]) -> dict[str, Any]:
    """Accuracy broken down by (modality, question_type), plus paper-style avgs."""
    totals: dict[tuple[str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for item in items:
        key = (item["modality"], item["question_type"])
        totals[key] += item["overall"]
        counts[key] += 1

    cells: dict[str, float] = {}
    for mod, qtype in sorted(counts):
        short = _QTYPE_SHORT.get(qtype, qtype)
        cells[f"{mod}/{short}"] = round(totals[(mod, qtype)] / counts[(mod, qtype)], 5)

    def _avg_for(pairs: list[tuple[str, str]]) -> float | None:
        num = den = 0.0
        for mod, qtype in pairs:
            if (mod, qtype) not in counts:
                continue
            num += totals[(mod, qtype)]
            den += counts[(mod, qtype)]
        return round(num / den, 5) if den else None

    paper_table = {
        "Audio": {
            "Count": cells.get("Audio/Count"),
            "Comp": cells.get("Audio/Comp"),
            "Avg": _avg_for([("Audio", "Counting"), ("Audio", "Comparative")]),
        },
        "Visual": {
            "Count": cells.get("Visual/Count"),
            "Local": cells.get("Visual/Local"),
            "Avg": _avg_for([("Visual", "Counting"), ("Visual", "Location")]),
        },
        "Audio-Visual": {
            "Exist": cells.get("Audio-Visual/Exist"),
            "Count": cells.get("Audio-Visual/Count"),
            "Local": cells.get("Audio-Visual/Local"),
            "Comp": cells.get("Audio-Visual/Comp"),
            "Temp": cells.get("Audio-Visual/Temp"),
            "Avg": _avg_for(
                [
                    ("Audio-Visual", "Existential"),
                    ("Audio-Visual", "Counting"),
                    ("Audio-Visual", "Location"),
                    ("Audio-Visual", "Comparative"),
                    ("Audio-Visual", "Temporal"),
                ]
            ),
        },
    }
    # Drop None placeholders for cleaner JSON
    paper_table = {
        mod: {k: v for k, v in vals.items() if v is not None} for mod, vals in paper_table.items()
    }
    return {"cells": cells, "paper_table": paper_table}


def music_avqa_aggregate_results(results):
    overall = sum(r["overall"] for r in results) / max(len(results), 1)
    cross = _cross_modality_qtype(results)
    return {
        "overall_accuracy": round(overall, 5),
        "modality_accuracy": _group_accuracy(results, "modality"),
        "question_type_accuracy": _group_accuracy(results, "question_type"),
        # Fine-grained: same layout as MUSIC-AVQA / AV-Master tables
        "modality_question_type_accuracy": cross["cells"],
        "paper_style_table": cross["paper_table"],
        "num_samples": len(results),
    }
