"""AVQA (Tsinghua) validation: 4-way multiple choice, exact option-letter match."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from sia_qge.prompts import tsinghua_prompt


def avqa_tsinghua_doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    path = doc["video_path"]
    if not Path(path).exists():
        raise FileNotFoundError(f"AVQA-Tsinghua video missing: {path}")
    return [path]


def avqa_tsinghua_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    # identical to the Stage-2 training prompt (sia_qge.prompts.tsinghua_prompt)
    return tsinghua_prompt(doc["question_text"], doc["multi_choice"])


def avqa_tsinghua_doc_to_target(doc):
    return str(doc.get("answer_letter", "")).strip().upper()


def _extract_letter(prediction: str) -> str:
    """The model is trained to emit just the letter; accept 'B', 'B.', '(B)' as the first token only."""
    m = re.match(r"\s*\(?([ABCD])(?![A-Za-z0-9])", str(prediction or ""))
    return m.group(1) if m else ""


def avqa_tsinghua_process_results(doc, result):
    gt = avqa_tsinghua_doc_to_target(doc)
    pred_raw = result[0] if isinstance(result, (list, tuple)) else result
    pred = _extract_letter(str(pred_raw))
    return {
        "avqa_tsinghua_accuracy": {
            "overall": 1.0 if gt and pred == gt else 0.0,
            "relation": doc.get("question_relation", "Unknown"),
            "question_type": doc.get("question_type", "Unknown"),
            "video_name": doc.get("video_name", ""),
            "gt": gt,
            "pred": pred,
        }
    }


def _group_accuracy(items: list[dict], key: str) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        totals[item[key]] += item["overall"]
        counts[item[key]] += 1
    return {k: round(totals[k] / counts[k], 5) for k in sorted(counts)}


def avqa_tsinghua_aggregate_results(results):
    overall = sum(r["overall"] for r in results) / max(len(results), 1)
    return {
        "overall_accuracy": round(overall, 5),
        "relation_accuracy": _group_accuracy(results, "relation"),
        "question_type_accuracy": _group_accuracy(results, "question_type"),
        "num_samples": len(results),
    }
