"""Prompt builders shared by training (``scripts/train_qge.py``) and evaluation (``lmms_eval`` tasks).

Keeping a single source of truth here guarantees that the text the model is fine-tuned on is exactly the text
it is evaluated on.
"""

from __future__ import annotations

import ast
import json
from typing import Any

# ----------------------------------------------------------------------------------------------------------------------
# MUSIC-AVQA
# ----------------------------------------------------------------------------------------------------------------------
MUSIC_POST_PROMPT = "\nAnswer with a single word or short phrase from the candidate list."


def fill_music_question(row: dict[str, Any]) -> str:
    """Replace the ``<Object>/<LR>/<ALR>`` placeholders of a MUSIC-AVQA question with its ``templ_values``."""
    question = row.get("question_content", "")
    raw = row.get("templ_values", "[]")
    try:
        values = ast.literal_eval(raw) if isinstance(raw, str) else list(raw)
    except (ValueError, SyntaxError):
        values = []
    if not values:
        return question
    filled, vi = question, 0
    for ph in ("<Object>", "<LR>", "<ALR>"):
        while ph in filled and vi < len(values):
            filled = filled.replace(ph, str(values[vi]), 1)
            vi += 1
    return filled


def music_prompt(row: dict[str, Any]) -> str:
    return f"{fill_music_question(row)}{MUSIC_POST_PROMPT}"


def music_answer(row: dict[str, Any]) -> str:
    # NOTE: the official MUSIC-AVQA json spells the key "anser".
    return str(row.get("anser", row.get("answer", ""))).strip().lower()


# ----------------------------------------------------------------------------------------------------------------------
# AVQA (Tsinghua) -- 4-way multiple choice, answer = option letter
# ----------------------------------------------------------------------------------------------------------------------
TSINGHUA_HEADER = (
    "Select the best answer to the following multiple-choice question based on the video and the subtitles. "
    "Respond with only the letter (A, B, C, or D) of the correct option.\n"
)
TSINGHUA_FOOTER = "\nAnswer with the option's letter from the given choices directly."


def tsinghua_prompt(question: str, choices: list[str]) -> str:
    opts = "\n".join(f"{'ABCD'[i]}.{c}" for i, c in enumerate(choices))
    return f"{TSINGHUA_HEADER}{question}\n{opts}{TSINGHUA_FOOTER}"


# ----------------------------------------------------------------------------------------------------------------------
# AVSD -- multi-turn dialogue, last answer is scored with CIDEr
# ----------------------------------------------------------------------------------------------------------------------
AVSD_MAX_HISTORY = 4


def avsd_conversation(history: list[tuple[str, str]], question: str, answer: str | None = None) -> list[dict[str, str]]:
    """LLaVA-style conversation (``human``/``gpt`` turns) for one AVSD question given ``history`` Q/A pairs."""
    convs: list[dict[str, str]] = []
    for q, a in history[-AVSD_MAX_HISTORY:]:
        convs.append({"from": "human", "value": str(q).strip()})
        convs.append({"from": "gpt", "value": str(a).strip()})
    convs.append({"from": "human", "value": str(question).strip()})
    if answer is not None:
        convs.append({"from": "gpt", "value": str(answer).strip()})
    return convs


def avsd_eval_context(history: list[tuple[str, str]], question: str) -> str:
    """Serialise an AVSD eval prompt as JSON so that the model wrapper can rebuild the multi-turn chat."""
    return json.dumps(avsd_conversation(history, question), ensure_ascii=False)


def truncate_avsd_training_dialog(convs: list[dict[str, str]], max_pairs: int = AVSD_MAX_HISTORY + 1) -> list[dict[str, str]]:
    """Keep the last ``max_pairs`` (human, gpt) pairs of a training dialogue (= history window + current turn)."""
    pairs, i = [], 0
    while i < len(convs):
        if convs[i].get("from") != "human":
            i += 1
            continue
        q = str(convs[i]["value"]).replace("<image>", "").strip()
        a = None
        if i + 1 < len(convs) and convs[i + 1].get("from") == "gpt":
            a = str(convs[i + 1]["value"]).strip()
            i += 2
        else:
            i += 1
        pairs.append((q, a))
    out: list[dict[str, str]] = []
    for q, a in pairs[-max_pairs:]:
        out.append({"from": "human", "value": q})
        if a is not None:
            out.append({"from": "gpt", "value": a})
    return out
