"""One worker per camera: read -> detect+track -> features -> fall logic -> events."""
from __future__ import annotations

import csv
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .config import AppCfg, CameraCfg, camera_fall_cfg
from .events import EventSink
from .fall_logic import FallDetector, State
from .features import extract_features
from .sources import open_source

log = logging.getLogger(__name__)

COLORS = {State.NORMAL: (0, 200, 0), State.FALLING: (0, 165, 255), State.DOWN: (0, 0, 255)}
GREY = (160, 160, 160)
CSV_COLS = ["ts", "track", "state", "armed", "valid", "joints", "angle", "aspect", "height",
            "sh_y", "box_top", "drop", "rise", "cues"]


class CameraWorker:
    def __init__(self, cam: CameraCfg, app: AppCfg, stop: threading.Event, show: bool = False,
                 debug_csv: str | None = None):
        self.cam, self.app, self.stop, self.show = cam, app, stop, show
        self.debug_csv = debug_csv
        self._csv = None
        self.fall_cfg = camera_fall_cfg(app, cam)
        self.fps = cam.process_fps or app.detector.process_fps
        self.finished = False
        self.latest_frame = None

    # ---------- supervision ----------
    def run_forever(self) -> None:
        """Restart the pipeline on any crash; the other cameras are unaffected."""
        while not self.stop.is_set() and not self.finished:
            try:
                self._run_once()
            except Exception:
                log.exception("[%s] pipeline crashed, restarting in 5s", self.cam.id)
                self.stop.wait(5.0)

    def _run_once(self) -> None:
        from ultralytics import YOLO  # lazy: keeps tests/imports light

        dcfg = self.app.detector
        # One model per camera: the tracker keeps its state inside the model.
        model = YOLO(dcfg.model)
        src = open_source(self.cam.source, self.cam.id, self.fps)
        detector = FallDetector(self.fall_cfg, self.cam.id)
        sink = EventSink(self.cam.id, self.app.output)
        min_interval = 1.0 / self.fps if src.live else 0.0
        if self.debug_csv:
            Path(self.debug_csv).parent.mkdir(parents=True, exist_ok=True)
            fh = open(self.debug_csv, "w", newline="", encoding="utf-8")
            self._csv = (fh, csv.writer(fh))
            self._csv[1].writerow(CSV_COLS)
            log.info("[%s] writing per-frame debug data to %s", self.cam.id, self.debug_csv)

        last_proc, t_log, n_frames, inf_ms = -1e9, time.time(), 0, 0.0
        log.info("[%s] started (source=%s, %.0f fps)", self.cam.id, self.cam.source, self.fps)
        try:
            while not self.stop.is_set():
                ok, frame, ts = src.read()
                if not ok:
                    if src.finished:
                        self.finished = True
                        log.info("[%s] end of video", self.cam.id)
                        break
                    continue
                if src.live and ts - last_proc < min_interval:
                    continue
                last_proc = ts

                t0 = time.time()
                try:
                    res = model.track(frame, persist=True, tracker=dcfg.tracker, conf=dcfg.conf,
                                      imgsz=dcfg.imgsz, device=dcfg.device, classes=[0],
                                      verbose=False)[0]
                except Exception:
                    log.exception("[%s] inference failed", self.cam.id)
                    self.stop.wait(0.5)
                    continue
                inf_ms += (time.time() - t0) * 1000
                n_frames += 1

                feats = self._features(res, ts, frame.shape)
                events = detector.process(feats, ts)
                self._write_debug(detector, ts)

                img = self._annotate(res, detector, ts)
                self.latest_frame = img
                sink.push_frame(ts, img)
                for ev in events:
                    sink.emit(ev, img)

                if self.show:
                    cv2.imshow(f"fall_guard: {self.cam.id}", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.stop.set()

                if time.time() - t_log >= 30:
                    dt = time.time() - t_log
                    log.info("[%s] health: %.1f fps, %.0f ms/frame, tracks=%d, dropped=%d",
                             self.cam.id, n_frames / dt, inf_ms / max(n_frames, 1),
                             len(detector.states), src.dropped)
                    t_log, n_frames, inf_ms = time.time(), 0, 0.0
        finally:
            src.close()
            sink.close()
            if self._csv:
                self._csv[0].close()
            if self.show:
                cv2.destroyAllWindows()

    # ---------- helpers ----------
    def _features(self, res, ts, shape):
        if res.boxes is None or res.boxes.id is None or res.keypoints is None:
            return []
        ids = res.boxes.id.int().cpu().tolist()
        boxes = res.boxes.xyxy.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()
        kc = (res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None
              else np.ones(kxy.shape[:2], dtype=np.float32))
        feats = []
        for i, tid in enumerate(ids):
            d = self.app.detector
            f = extract_features(ts, tid, boxes[i], kxy[i], kc[i], d.kpt_conf,
                                 frame_wh=(shape[1], shape[0]), edge_margin=d.edge_margin,
                                 min_height_frac=d.min_height_frac,
                                 require_full_body=d.require_full_body)
            if self._in_ignore_zone(f.cx, f.cy, shape):
                continue
            feats.append(f)
        return feats

    def _in_ignore_zone(self, x, y, shape) -> bool:
        h, w = shape[:2]
        for poly in self.cam.ignore_zones:
            pts = np.array([[px * w, py * h] for px, py in poly], dtype=np.float32)
            if cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0:
                return True
        return False

    def _write_debug(self, detector: FallDetector, ts) -> None:
        if not self._csv:
            return
        for st in detector.states.values():
            l = st.last
            if l is None or st.last_seen != ts:
                continue
            self._csv[1].writerow([
                round(ts, 3), st.track_id, st.state.value, int(st.armed), int(l.valid), l.n_joints,
                "" if l.torso_angle is None else round(l.torso_angle, 1), round(l.aspect, 2),
                round(l.height), "" if l.sh_y is None else round(l.sh_y), round(l.box[1]),
                st.dbg.get("drop", ""), st.dbg.get("rise", ""), st.dbg.get("cues", "")])

    def _annotate(self, res, detector: FallDetector, ts):
        img = res.plot()
        n_seen = n_armed = 0
        for st in detector.states.values():
            l = st.last
            if l is None or st.last_seen != ts:
                continue
            n_seen += 1
            active = st.armed or st.state is not State.NORMAL
            n_armed += active
            x1, y1, _, _ = (int(v) for v in l.box)
            color = COLORS[st.state] if active else GREY
            cv2.putText(img, st.label(), (x1, max(y1 - 24, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, color, 2, cv2.LINE_AA)
            if self.show:
                info = (f"ang={'-' if l.torso_angle is None else round(l.torso_angle)} asp={l.aspect:.2f} "
                        f"drop={st.dbg.get('drop', 0):.2f} full_body={'Y' if l.valid else 'N'}")
                cv2.putText(img, info, (x1, min(int(l.box[3]) + 18, img.shape[0] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        status = f"{self.cam.id}  t={ts:.1f}s"
        if n_seen and not n_armed:
            status += "   [not armed: need full body visible, standing]"
        cv2.putText(img, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return img
