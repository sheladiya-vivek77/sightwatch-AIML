"""
Check the smoking model and score video files with the notebook's `score_clip` rule.

    python -m smoking_guard.check_model                     # load + sanity checks
    python -m smoking_guard.check_model clip.mp4 folder/    # score videos

For each video it prints:
  zero-shot  -> alert filter : KEEP the analytic alert if >= 0.85, else DROP
  combined   -> detector     : SMOKING if >= 0.75
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .engine import ZS_FILTER, SmokingModel, score_clip

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    print("Loading YOLO11s + SigLIP + classifier (first run downloads SigLIP, ~3.5 GB)...")
    t0 = time.time()
    m = SmokingModel.get()
    from .engine import MODEL_DIR
    print(f"  ready in {time.time() - t0:.0f}s on {m.device} | model {MODEL_DIR.name} | classifier: {m.has_classifier} "
          f"| detector threshold {m.detect_threshold} | alert-filter threshold {ZS_FILTER}")

    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (200, 120, 3), dtype=np.uint8), np.zeros((200, 120, 3), np.uint8)]
    t0 = time.time()
    zs, clf = m.score_crops(crops)
    print(f"  sanity: zero-shot {np.round(zs, 3)} classifier {None if clf is None else np.round(clf, 3)} "
          f"({(time.time() - t0) * 1000 / len(crops):.0f} ms/crop)")
    ok = bool(np.all((zs >= 0) & (zs <= 1))) and abs(zs[0] - zs[1]) > 1e-6
    print("  -> PASS" if ok else "  -> FAIL")

    videos = []
    for p in map(Path, args.paths):
        videos += sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS) if p.is_dir() else [p]
    if args.limit:
        videos = videos[:args.limit]
    for v in videos:
        t0 = time.time()
        r = score_clip(str(v), m)
        print(f"  {v.name[:50]:<50} zero-shot {r['zs']:.3f} -> alert {'KEEP' if r['keep_alert'] else 'DROP'} | "
              f"combined {r['combo']:.3f} -> {'SMOKING' if r['smoking'] else 'no smoking'} "
              f"(peak @ {r['peak_t']}s, {r['frames']} frames, {time.time() - t0:.0f}s)")
        for sg in r["segments"]:
            print(f"      smoking {sg['start_s']}-{sg['end_s']}s (peak {sg['peak']})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
