"""
Check that the vandalism model loads and works, using the same pipeline as the live feed.

    python -m vandalism_guard.check_model                      # sanity checks only
    python -m vandalism_guard.check_model clip1.mp4 dir/       # + scan videos / folders
    python -m vandalism_guard.check_model --threshold 0.7 vandal_1.mp4 normal_1.mp4

Files named vandal* / normal* are scored against that label (like the notebook's batch scan).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .engine import (DEFAULT_THRESHOLD, NUM_FRAMES, SAMPLE_FPS, SMOOTH_K, STEP, VandalismModel,
                     prepare_frame)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def sanity_checks(model: VandalismModel) -> bool:
    ok = True
    rng = np.random.default_rng(0)
    black = [prepare_frame(np.zeros((360, 640, 3), np.uint8))] * NUM_FRAMES
    noise = [prepare_frame(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)) for _ in range(NUM_FRAMES)]
    t0 = time.time()
    p_black = model.predict(black)
    dt = (time.time() - t0) * 1000
    p_noise = model.predict(noise)
    p_black2 = model.predict(black)
    print(f"  device                 : {model.device}")
    print(f"  labels                 : {model.model.config.id2label}")
    print(f"  P(vandalism) black clip: {p_black:.4f}")
    print(f"  P(vandalism) noise clip: {p_noise:.4f}")
    print(f"  inference time / window: {dt:.0f} ms (needs < {STEP / SAMPLE_FPS * 1000:.0f} ms per camera for real time)")
    for name, p in [("black", p_black), ("noise", p_noise)]:
        if not (0.0 <= p <= 1.0) or np.isnan(p):
            print(f"  FAIL: {name} probability out of range"); ok = False
    if abs(p_black - p_black2) > 1e-4:
        print("  FAIL: same input gave different outputs (model not in eval mode?)"); ok = False
    if abs(p_black - p_noise) < 1e-6:
        print("  FAIL: output does not depend on input (weights not loaded?)"); ok = False
    return ok


def scan(model: VandalismModel, path: Path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    skip = max(1, round(fps / SAMPLE_FPS))
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % skip == 0:
            frames.append(prepare_frame(f))
        i += 1
    cap.release()
    scores = []
    for s in range(0, len(frames) - NUM_FRAMES + 1, STEP):
        scores.append((s * skip / fps, model.predict(frames[s:s + NUM_FRAMES])))
    return scores, i / fps


def expected_label(name: str) -> str:
    n = name.lower()
    return "vandalism" if n.startswith("vandal") else "normal" if n.startswith("normal") else "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="video files or folders")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--limit", type=int, default=0, help="max videos to scan (0 = all)")
    args = ap.parse_args()

    print("Loading model...")
    t0 = time.time()
    model = VandalismModel.get()
    print(f"  loaded from {model.model_dir} in {time.time() - t0:.1f}s")
    print("Sanity checks:")
    ok = sanity_checks(model)
    print("  -> PASS" if ok else "  -> FAIL")

    videos = []
    for p in map(Path, args.paths):
        if p.is_dir():
            videos += sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS)
        elif p.is_file():
            videos.append(p)
    if args.limit:
        videos = videos[:args.limit]
    if not videos:
        sys.exit(0 if ok else 1)

    print(f"\nScanning {len(videos)} video(s), threshold {args.threshold}:")
    correct = scored = 0
    for v in videos:
        t0 = time.time()
        scores, dur = scan(model, v)
        if not scores:
            print(f"  {v.name[:48]:<48} too short ({dur:.1f}s)")
            continue
        p = np.array([s for _, s in scores])
        sm = np.convolve(p, np.ones(SMOOTH_K) / SMOOTH_K, mode="valid") if len(p) >= SMOOTH_K else p[:1] * 0 + p.mean()
        top = float(sm.max())
        verdict = "vandalism" if top >= args.threshold else "normal"
        exp = expected_label(v.name)
        mark = ""
        if exp != "?":
            scored += 1
            correct += exp == verdict
            mark = "OK" if exp == verdict else "WRONG"
        t_top = scores[int(np.argmax(p))][0]
        print(f"  {v.name[:48]:<48} {dur:6.1f}s  max_smoothed={top:.3f}  mean={p.mean():.3f}  "
              f"peak@{t_top:.0f}s  -> {verdict:<9} {mark}  ({time.time() - t0:.0f}s)")
    if scored:
        print(f"\nLabeled accuracy: {correct}/{scored}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
