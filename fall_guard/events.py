"""Event output: snapshot, pre/post-roll clip, JSONL log, optional webhook.

Frames are kept in a rolling buffer as JPEG bytes (about 100 KB each) instead of
raw arrays, so a 10 s buffer per camera stays small. Clip encoding runs in a
background thread and never blocks detection.
"""
from __future__ import annotations

import json
import logging
import threading
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import OutputCfg
from .fall_logic import FallEvent, Severity

log = logging.getLogger(__name__)


class EventSink:
    def __init__(self, camera_id: str, cfg: OutputCfg):
        self.camera_id, self.cfg = camera_id, cfg
        self.dir = Path(cfg.dir) / camera_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._pre: deque = deque()
        self._pending: list[dict] = []
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"sink-{camera_id}")

    # ---- called for every processed frame ----
    def push_frame(self, ts: float, frame) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
        if not ok:
            return
        item = (ts, buf.tobytes())
        self._pre.append(item)
        while self._pre and ts - self._pre[0][0] > self.cfg.pre_secs:
            self._pre.popleft()
        still = []
        for p in self._pending:
            p["frames"].append(item)
            if ts >= p["end_ts"]:
                self._pool.submit(self._write_clip, p)
            else:
                still.append(p)
        self._pending = still

    # ---- called when the detector raises an event ----
    def emit(self, ev: FallEvent, frame) -> dict:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        eid = f"{stamp}_{ev.kind}_t{ev.track_id}"
        snap = self.dir / f"{eid}.jpg"
        cv2.imwrite(str(snap), frame)

        record = {
            "event_id": eid, "camera_id": self.camera_id, "kind": ev.kind,
            "severity": ev.severity.value, "track_id": ev.track_id,
            "stream_ts": round(ev.ts, 2), "wall_time": datetime.now().isoformat(timespec="seconds"),
            "details": ev.details, "snapshot": str(snap),
        }
        if self.cfg.save_clips and ev.severity is not Severity.INFO:
            clip = self.dir / f"{eid}.mp4"
            record["clip"] = str(clip)
            self._pending.append({"path": clip, "frames": list(self._pre),
                                  "end_ts": ev.ts + self.cfg.post_secs})

        with self._lock, open(self.dir / "events.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        level = {"info": logging.INFO, "warning": logging.WARNING}.get(ev.severity.value, logging.CRITICAL)
        log.log(level, "[%s] %s (%s) track=%s %s", self.camera_id, ev.kind.upper(),
                ev.severity.value, ev.track_id, ev.details)

        if self.cfg.webhook_url:
            self._pool.submit(self._post, record)
        return record

    # ---- background work ----
    def _write_clip(self, p: dict) -> None:
        try:
            frames = p["frames"]
            if len(frames) < 2:
                return
            fps = max(1.0, (len(frames) - 1) / max(frames[-1][0] - frames[0][0], 0.1))
            first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
            h, w = first.shape[:2]
            vw = cv2.VideoWriter(str(p["path"]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for _, jpg in frames:
                vw.write(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))
            vw.release()
            log.info("[%s] clip saved: %s", self.camera_id, p["path"])
        except Exception:
            log.exception("[%s] clip write failed", self.camera_id)

    def _post(self, record: dict) -> None:
        data = json.dumps(record).encode()
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.cfg.webhook_url, data=data,
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=5).read()
                return
            except Exception as exc:
                log.warning("[%s] webhook attempt %d failed: %s", self.camera_id, attempt + 1, exc)
                threading.Event().wait(2 ** attempt)

    def close(self) -> None:
        self._pending = []
        try:
            self._pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            self._pool.shutdown(wait=False)
