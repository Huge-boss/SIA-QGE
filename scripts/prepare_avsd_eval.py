"""Build the AVSD (DSTC10 mock test, single reference) eval file used by ``lmms_eval/tasks/avsd``.

Each record contains the video, the dialogue ``history`` (list of [question, answer], the model sees the last 4 pairs),
the current ``question`` and the reference ``answer`` (the CIDEr ground truth is read from the COCO-style file).

    python scripts/prepare_avsd_eval.py --root XXX/AVSD --out XXX/AVSD/annotations/avsd_official_test_multiturn.json
"""

import argparse
import json
from pathlib import Path


def _s(x):
    if isinstance(x, list):
        x = x[0] if x else ""
    return str(x if x is not None else "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="AVSD root")
    ap.add_argument("--mock", default=None, help="default: <root>/annotations/mock_test_set4DSTC10-AVSD_from_DSTC7_singref.json")
    ap.add_argument("--video-dir", default=None, help="default: <root>/videos_extract_test/Charades_vu17_test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    mock = Path(args.mock) if args.mock else root / "annotations" / "mock_test_set4DSTC10-AVSD_from_DSTC7_singref.json"
    vdir = Path(args.video_dir) if args.video_dir else root / "videos_extract_test" / "Charades_vu17_test"
    raw = json.load(open(mock))
    dialogs = raw["dialogs"] if isinstance(raw, dict) and "dialogs" in raw else raw
    out, missing = [], 0
    for item in dialogs:
        image_id = item.get("image_id") or item.get("video_id")
        turns = [(_s(t.get("question", t.get("q"))), _s(t.get("answer", t.get("a")))) for t in item.get("dialog", []) if isinstance(t, dict)]
        if not turns:
            continue
        vp = vdir / f"{image_id}.mp4"
        missing += not vp.exists()
        out.append({"image_id": image_id, "video_path": str(vp), "history": [list(t) for t in turns[:-1]],
                    "question": turns[-1][0], "answer": turns[-1][1]})
    json.dump(out, open(args.out, "w"), ensure_ascii=False)
    print(f"wrote {len(out)} dialogues -> {args.out} (missing videos: {missing})")


if __name__ == "__main__":
    main()
