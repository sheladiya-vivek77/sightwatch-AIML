"""
Measure the smoking alert rule on labelled videos, and tune its settings.

    python -m smoking_guard.evaluate --videos D:/smoking_eval --fps 5

--videos holds one folder per label. Folders whose name contains "smok" (or the names given with
--positive) are smoking; every other folder is normal footage. Subfolders are searched too:

    smoking_eval/
      smoking/   clip1.mp4 ...
      normal/    clip7.mp4 ...

Each video is scored once at --fps frames per second (person boxes + scores for every person) and
the scores are cached in --out, so trying other thresholds and rule settings is instant. --fps 5 is
close to what the GPU server checks; --fps 0.5 is this PC's one check every 2 s.

For each video it then asks: would the camera have raised an alert?
  old rule: most smoking-looking person per frame, averaged with the frame ~2 s earlier
            (what live cameras did before smoking_guard/tracking.py)
  new rule: per person, the same person over the threshold in N slots within W seconds
and prints recall (smoking videos caught), false-alarm rate (normal videos that alerted) and
precision for a range of thresholds and settings, plus the best ones. A CSV of every row is saved.

The scoring runs on this PC's CPU/GPU (SigLIP so400m is slow on a CPU: minutes per video).
To run it on Colab, copy the repo with the model bundle there and run the same command.
Keep a set of videos you never tune on, to check the final choice.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def find_videos(root: Path, positive: list) -> list:
    out = []
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() not in VIDEO_EXTS or not f.is_file():
            continue
        parts = [p.lower() for p in f.relative_to(root).parts[:-1]]
        if not parts:
            continue                                  # files must sit in a label folder
        pos = any(any(k in p for k in positive) for p in parts)
        out.append((f, 1 if pos else 0, parts[0]))
    return out


def score_video(path: Path, fps: float, model) -> dict:
    """Every person in a frame every 1/fps s -> {"fps", "frames": [[t, [[x1,y1,x2,y2,zs,combo], ...]], ...]}"""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    vfps = cap.get(cv2.CAP_PROP_FPS)
    vfps = vfps if vfps and 0 < vfps < 241 else 25.0
    step, nxt, i = vfps / fps, 0.0, 0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i >= nxt - 1e-6:
            people = model.score_frame(f)
            frames.append([round(i / vfps, 3), [[round(v, 1) for v in p["box"]] + [round(p["zs"], 4), round(p["combo"], 4)]
                                                for p in people]])
            nxt += step
        i += 1
    cap.release()
    return {"fps": fps, "frames": frames}


def _people(row):
    return [{"box": p[:4], "zs": p[4], "combo": p[5]} for p in row]


def old_rule_alerts(frames, thr: float, every_s: float = 2.0) -> bool:
    hist = []
    for t, row in frames:
        c = max((p[5] for p in row), default=0.0)
        best = None
        for ht, hc in reversed(hist):
            if best is None or abs(ht - (t - every_s)) < abs(best[0] - (t - every_s)):
                best = (ht, hc)
            if ht < t - every_s:
                break
        if best is not None and abs(best[0] - (t - every_s)) > every_s:
            best = None
        hist.append((t, c))
        if (c if best is None else (c + best[1]) / 2) >= thr:
            return True
    return False


def new_rule_alerts(frames, thr: float, **settings):
    """-> (alerted, stream time of the first alert or None)"""
    from smoking_guard.tracking import SmokingRule

    rule = SmokingRule(thr, None, **settings)
    for t, row in frames:
        if rule.update(t, _people(row))["alert"]:
            return True, t
    return False, None


def metrics(decisions):
    tp = sum(1 for y, a in decisions if y and a)
    fn = sum(1 for y, a in decisions if y and not a)
    fp = sum(1 for y, a in decisions if not y and a)
    tn = sum(1 for y, a in decisions if not y and not a)
    rec = tp / (tp + fn) if tp + fn else float("nan")
    far = fp / (fp + tn) if fp + tn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "recall": rec, "false_alarm_rate": far,
            "precision": prec, "f1": f1}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, type=Path, help="folder with one subfolder per label")
    ap.add_argument("--positive", default="smok", help="comma-separated folder-name parts that mean smoking")
    ap.add_argument("--fps", type=float, default=5.0, help="checks per second to simulate (default 5)")
    ap.add_argument("--out", type=Path, default=None, help="cache + report folder (default: output/smoking_eval)")
    ap.add_argument("--thresholds", default="0.60:0.92:0.02", help="start:stop:step")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    out = args.out or root / "output" / "smoking_eval"
    (out / "cache").mkdir(parents=True, exist_ok=True)
    videos = find_videos(args.videos, [k.strip().lower() for k in args.positive.split(",") if k.strip()])
    if not videos:
        sys.exit(f"No videos in label folders under {args.videos}")
    npos = sum(y for _, y, _ in videos)
    print(f"{len(videos)} videos: {npos} smoking, {len(videos) - npos} normal "
          f"(folders: {', '.join(sorted({g for *_, g in videos}))})")
    if npos == 0 or npos == len(videos):
        print("Warning: both smoking and normal videos are needed for recall AND false-alarm rate.")

    from smoking_guard.engine import COMBO_DETECT, MODEL_DIR

    model = None
    scored = []
    for k, (f, y, g) in enumerate(videos, 1):
        st = f.stat()
        key = hashlib.sha1(f"{f.resolve()}|{st.st_size}|{st.st_mtime_ns}|{args.fps}|{MODEL_DIR.name}".encode()).hexdigest()[:16]
        cf = out / "cache" / f"{key}.json"
        if cf.exists():
            data = json.loads(cf.read_text())
        else:
            if model is None:
                from smoking_guard.engine import SmokingModel

                print("Loading the smoking model ...", flush=True)
                model = SmokingModel.get()
            t0 = time.time()
            data = score_video(f, args.fps, model)
            cf.write_text(json.dumps(data))
            print(f"  [{k}/{len(videos)}] {g}/{f.name}: {len(data['frames'])} frames in {time.time() - t0:.0f} s", flush=True)
        scored.append((f, y, data["frames"]))

    a, b, s = (float(x) for x in args.thresholds.split(":"))
    thresholds = [round(a + i * s, 4) for i in range(int(math.floor((b - a) / s + 1e-9)) + 1)]
    if round(COMBO_DETECT, 4) not in thresholds:
        thresholds = sorted(thresholds + [round(COMBO_DETECT, 4)])

    rows = []
    for thr in thresholds:
        m = metrics([(y, old_rule_alerts(fr, thr)) for _, y, fr in scored])
        rows.append({"rule": "old", "threshold": thr, "min_px": 48, "hits": 1, "window_s": 2, **m})
    for min_px in (48, 72, 96, 128):
        for hits, window in ((1, 12), (2, 12), (3, 12), (2, 20), (3, 20)):
            for thr in thresholds:
                d = [(y, new_rule_alerts(fr, thr, min_alert_px=min_px, confirm_hits=hits,
                                         confirm_window_s=window)[0]) for _, y, fr in scored]
                rows.append({"rule": "new", "threshold": thr, "min_px": min_px, "hits": hits,
                             "window_s": window, **metrics(d)})

    rep = out / f"report_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(rep, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def line(r):
        return (f"{r['rule']:>4}  thr {r['threshold']:.2f}  min {r['min_px']:>3}px  {r['hits']} hits/{r['window_s']:>2}s  "
                f"recall {r['recall']:.2f}  false alarms {r['false_alarm_rate']:.2f}  precision {r['precision']:.2f}  "
                f"F1 {r['f1']:.2f}  (tp {r['tp']} fn {r['fn']} fp {r['fp']} tn {r['tn']})")

    cur = round(COMBO_DETECT, 4)
    print(f"\nAt the current threshold {cur} ({MODEL_DIR.name}):")
    print(line(next(r for r in rows if r["rule"] == "old" and r["threshold"] == cur)))
    from smoking_guard.tracking import _rule_defaults

    dflt = _rule_defaults(MODEL_DIR)
    for r in rows:
        if (r["rule"] == "new" and r["threshold"] == cur and r["min_px"] == dflt["min_alert_px"]
                and r["hits"] == dflt["confirm_hits"] and r["window_s"] == dflt["confirm_window_s"]):
            print(line(r) + "   <- live settings")
    print("\nBest F1 overall:")
    for r in sorted(rows, key=lambda r: (-r["f1"], r["false_alarm_rate"]))[:8]:
        print(line(r))
    print("\nMost smoking caught with at most 5% false alarms:")
    ok = [r for r in rows if r["false_alarm_rate"] <= 0.05]
    for r in sorted(ok, key=lambda r: (-r["recall"], r["false_alarm_rate"]))[:5]:
        print(line(r))
    if not ok:
        print("  (none)")
    print(f"\nEvery row: {rep}")
    print("To use a setting live: SMOKING_THRESHOLD, SMOKING_MIN_ALERT_PX, SMOKING_CONFIRM_HITS, "
          "SMOKING_CONFIRM_WINDOW_S (or an \"alert_rule\" block in the bundle's config.json).")


if __name__ == "__main__":
    main()
