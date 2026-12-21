"""
Per-person alert rule for the smoking detector (live cameras, video files and smoking_guard.evaluate).

The model scores each person crop on its own. Before this module, the camera's score was the most
smoking-looking person in a frame, averaged with the frame 2 s earlier, and one such score over the
threshold raised an alert. That had two weaknesses:
  - the two frames could show two different people;
  - on the GPU server, which checks nearly every frame instead of one every 2 s, there are many
    more chances for a passing glitch to cross the threshold.

Now each person is followed from frame to frame (cheap box matching, no extra model), and:
  1. a person's score is the mean of their own scores over the last SMOOTH_S seconds (on the CPU,
     one check every 2 s, this is the old 2-frame mean, per person);
  2. a person is "confirmed" when that score was over the threshold in at least CONFIRM_HITS
     different SLOT_S-second slots within the last CONFIRM_WINDOW_S seconds: the same person has to
     look like smoking more than once, whatever the checking rate;
  3. people shorter than MIN_ALERT_PX (full-resolution pixels) are scored and shown but never alert:
     a cigarette on them is a pixel or two, and their crops are mostly noise.

Defaults can be changed with environment variables, or with an "alert_rule" block in the model
bundle's config.json: {"min_alert_px": 96, "confirm_hits": 2, "confirm_window_s": 12}.
Tune them with `python -m smoking_guard.evaluate` on labelled videos.
"""
from __future__ import annotations

import json
import math
import os
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional


def _rule_defaults(model_dir: Optional[Path]) -> dict:
    d = {"min_alert_px": 96, "confirm_hits": 2, "confirm_window_s": 12.0, "smooth_s": 2.0, "slot_s": 2.0}
    if model_dir is not None:
        try:
            cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            d.update({k: v for k, v in (cfg.get("alert_rule") or {}).items() if k in d})
        except Exception:
            pass
    env = {"min_alert_px": "SMOKING_MIN_ALERT_PX", "confirm_hits": "SMOKING_CONFIRM_HITS",
           "confirm_window_s": "SMOKING_CONFIRM_WINDOW_S"}
    for k, var in env.items():
        if os.getenv(var):
            d[k] = float(os.environ[var])
    d["min_alert_px"] = float(d["min_alert_px"])
    d["confirm_hits"] = max(1, int(d["confirm_hits"]))
    return d


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class _Track:
    __slots__ = ("id", "box", "first_t", "last_t", "samples", "hits", "s", "sz")

    def __init__(self, tid: int, box, t: float):
        self.id, self.box, self.first_t, self.last_t = tid, box, t, t
        self.samples: deque = deque()   # (t, zs, combo)
        self.hits: deque = deque()      # (slot, t) where the smoothed score was over the threshold
        self.s = self.sz = 0.0          # smoothed combined / zero-shot score


class SmokingRule:
    """Feed it every scored frame in stream-time order with update(); it marks up the people and
    says who should raise an alert."""

    def __init__(self, threshold: float, model_dir: Optional[Path] = None, **overrides):
        cfg = {**_rule_defaults(model_dir), **overrides}
        self.threshold = float(threshold)
        self.min_alert_px = float(cfg["min_alert_px"])
        self.confirm_hits = max(1, int(cfg["confirm_hits"]))
        self.confirm_window_s = float(cfg["confirm_window_s"])
        self.smooth_s = float(cfg["smooth_s"])
        self.slot_s = float(cfg["slot_s"])
        self.reset()

    def describe(self) -> str:
        if self.confirm_hits == 1:
            return "1 hit"
        return f"{self.confirm_hits} hits in {self.confirm_window_s:g} s"

    def reset(self) -> None:
        self._tracks: Dict[int, _Track] = {}
        self._next_id = 1
        self._last_t: Optional[float] = None
        self._gap = 0.0                 # typical time between scored frames (EMA)

    # ------------------------------------------------------------------ matching
    def _match(self, t: float, boxes: List[list]) -> List[_Track]:
        """One track per box (new ones for boxes nothing matches)."""
        pairs = []
        for tr in self._tracks.values():
            dt = max(0.0, t - tr.last_t)
            th = max(1.0, tr.box[3] - tr.box[1])
            gate = 0.4 + 0.6 * min(dt, 4.0)      # body heights a person may move in dt
            for j, b in enumerate(boxes):
                bh = max(1.0, b[3] - b[1])
                if not 0.6 <= bh / th <= 1.0 / 0.6:
                    continue
                o = iou(tr.box, b)
                if o >= 0.3:
                    cost = 1.0 - o
                else:
                    d = math.hypot((tr.box[0] + tr.box[2] - b[0] - b[2]) / 2,
                                   (tr.box[1] + tr.box[3] - b[1] - b[3]) / 2) / ((th + bh) / 2)
                    if d > gate:
                        continue
                    cost = 1.0 + d
                pairs.append((cost, tr.id, j))
        pairs.sort()
        out: List[Optional[_Track]] = [None] * len(boxes)
        used = set()
        for _cost, tid, j in pairs:
            if tid in used or out[j] is not None:
                continue
            used.add(tid)
            out[j] = self._tracks[tid]
        for j, b in enumerate(boxes):
            if out[j] is None:
                tr = _Track(self._next_id, b, t)
                self._next_id += 1
                self._tracks[tr.id] = tr
                out[j] = tr
        return out

    # ------------------------------------------------------------------ the rule
    def update(self, t: float, people: List[dict]) -> dict:
        """people: [{"box": [x1, y1, x2, y2] (full-resolution pixels), "zs", "combo"}], scored at
        stream time t. Adds to each person: tid, s (smoothed score), small, hit, confirmed.
        Returns {"zs", "combo": highest smoothed scores among people tall enough to alert,
                 "alert": the people who should raise an alert now}."""
        if self._last_t is not None:
            if t < self._last_t:                     # stream went back (seek, loop): start again
                self.reset()
            else:
                gap = t - self._last_t
                self._gap = gap if self._gap == 0 else 0.8 * self._gap + 0.2 * gap
        self._last_t = t

        ttl = max(4.0, 2.5 * self._gap)
        for tid in [k for k, tr in self._tracks.items() if t - tr.last_t > ttl]:
            del self._tracks[tid]

        # keep at least the previous check in the average when checks are far apart (slow CPU)
        smooth = max(self.smooth_s, 1.5 * self._gap)
        window = max(self.confirm_window_s, 1.2 * self.confirm_hits * self._gap)
        best_z = best_c = 0.0
        alert = []
        tracks = self._match(t, [p["box"] for p in people])
        for p, tr in zip(people, tracks):
            tr.box, tr.last_t = p["box"], t
            tr.samples.append((t, float(p["zs"]), float(p["combo"])))
            while tr.samples and tr.samples[0][0] < t - smooth - 1e-6:
                tr.samples.popleft()
            n = len(tr.samples)
            tr.sz = sum(s[1] for s in tr.samples) / n
            tr.s = sum(s[2] for s in tr.samples) / n
            small = (p["box"][3] - p["box"][1]) < self.min_alert_px
            hit = not small and tr.s >= self.threshold
            if hit:
                slot = math.floor(t / self.slot_s)
                if not tr.hits or tr.hits[-1][0] != slot:
                    tr.hits.append((slot, t))
            while tr.hits and tr.hits[0][1] < t - window:
                tr.hits.popleft()
            confirmed = hit and len(tr.hits) >= self.confirm_hits
            p.update(tid=tr.id, s=round(tr.s, 4), sz=round(tr.sz, 4), small=small, hit=hit, confirmed=confirmed)
            if not small:
                best_z, best_c = max(best_z, tr.sz), max(best_c, tr.s)
            if confirmed:
                alert.append(p)
        return {"zs": best_z, "combo": best_c, "alert": alert}
