"""AVSD (DSTC-style official test): multi-turn dialogue, CIDEr on the last answer."""

from __future__ import annotations

import os
from pathlib import Path

from sia_qge.prompts import avsd_eval_context

GT_FILE = Path(os.getenv("AVSD_COCO_GT", "XXX/AVSD/annotations/coco_version_test_gt.json"))  # set AVSD_COCO_GT


def avsd_doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    path = doc["video_path"]
    if not Path(path).exists():
        raise FileNotFoundError(f"AVSD video missing: {path}")
    return [path]


def avsd_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """JSON-serialised multi-turn chat (last 4 history pairs + current question); ``models/sia_qge.py`` rebuilds
    the ChatML dialogue from it, exactly like the training data (see ``sia_qge.prompts``)."""
    history = [(h[0], h[1]) for h in doc.get("history", [])]
    return avsd_eval_context(history, doc["question"])


def avsd_doc_to_target(doc):
    return str(doc.get("answer", "")).strip()


def avsd_process_results(doc, result):
    pred = result[0] if isinstance(result, (list, tuple)) else result
    return {"avsd_cider": {"image_id": doc["image_id"], "caption": str(pred).strip()}}


def avsd_aggregate_cider(results: list[dict], args=None):
    """CIDEr against the official ``coco_version_test_gt.json`` (PTB tokenizer, no SPICE/METEOR/Java-heavy metrics)."""
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocotools.coco import COCO

    coco = COCO(str(GT_FILE))
    gts, res = {}, {}
    for r in results:
        iid = r["image_id"]
        res[iid] = [{"caption": r["caption"]}]
        gts[iid] = [{"caption": a["caption"]} for a in coco.loadAnns(coco.getAnnIds(imgIds=[iid]))]
    tok = PTBTokenizer()
    score, _ = Cider().compute_score(tok.tokenize(gts), tok.tokenize(res))
    return {"CIDEr": float(score), "CIDEr_x100": float(score) * 100.0, "num_samples": len(results)}
