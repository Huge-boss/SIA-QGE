"""Build the AVQA (Tsinghua) validation file used by ``lmms_eval/tasks/avqa_tsinghua``.

Reads ``annotations/val_qa.json`` and keeps the questions whose video exists locally.

    python scripts/prepare_tsinghua_eval.py --root XXX/AVQA-Tsinghua --out XXX/AVQA-Tsinghua/val_eval.json
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="AVQA-Tsinghua root (annotations/, videos/)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    rows = json.load(open(root / "annotations" / "val_qa.json"))
    keep, missing = [], 0
    for r in rows:
        vp = root / "videos" / f"{r['video_name']}.mp4"
        if not vp.exists():
            missing += 1
            continue
        keep.append({
            "id": r["id"], "video_name": r["video_name"], "video_path": str(vp),
            "question_text": r["question_text"], "multi_choice": r["multi_choice"],
            "answer_idx": r["answer"], "answer_letter": "ABCD"[int(r["answer"])],
            "question_relation": r.get("question_relation", "Unknown"), "question_type": r.get("question_type", "Unknown"),
        })
    json.dump(keep, open(args.out, "w"), ensure_ascii=False)
    print(f"wrote {len(keep)} questions -> {args.out} (dropped {missing} with missing video)")


if __name__ == "__main__":
    main()
