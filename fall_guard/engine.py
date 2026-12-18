from __future__ import annotations

import os
import time
import queue
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable
import cv2
import numpy as np
from ultralytics import YOLO

from .calibration import CalibrationCache, CubeCalibration, SolvedCalibration
from .config import AppCfg, CameraCfg, DetectorCfg, FallCfg, OutputCfg
from .events import EventSink
from .fall_logic import FallDetector, State, FallEvent
from .features import extract_features

log = logging.getLogger(__name__)

# Colors for bounding boxes & skeletons
STATE_COLORS = {
    State.NORMAL: (0, 220, 0),       # Green
    State.FALLING: (0, 165, 255),    # Orange
    State.DOWN: (0, 0, 255),         # Bright Red
}
GREY = (140, 140, 140)

# COCO 17 Keypoint Skeleton pairs
SKELETON_PAIRS = [
    (0, 1), (0, 2), (1, 3), (2, 4),               # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),     # Arms
    (5, 11), (6, 12), (11, 12),                  # Torso
    (11, 13), (13, 15), (12, 14), (14, 16)       # Legs
]

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "yolo11n-pose_openvino_model"
FALLBACK_MODEL = ROOT_DIR / "models" / "yolo11n-pose.pt"


def _hud_overlay(solved: SolvedCalibration) -> Optional[dict]:
    """Calibrated cube wireframe + axes in normalised coordinates (for browser-side drawing)."""
    c = solved.overlay_corners
    if len(c) != 8:
        return None
    fx, fy = 1.0 / max(1, solved.width), 1.0 / max(1, solved.height)

    def n(p):
        return [round(p[0] * fx, 4), round(p[1] * fy, 4)]

    ax = solved.overlay_axes or {}
    return {
        "floor": [n(p) for p in c[:4]],
        "top": [n(p) for p in c[4:]],
        "grid": [n(a) + n(b) for a, b in solved.overlay_grid],
        "axes": {k: n(v) for k, v in ax.items() if k in ("origin", "x", "y", "z")},
    }


def get_best_model_path() -> str:
    """Selects OpenVINO FP16 model if available, else PyTorch weights."""
    if DEFAULT_MODEL_DIR.exists():
        return str(DEFAULT_MODEL_DIR)
    if FALLBACK_MODEL.exists():
        return str(FALLBACK_MODEL)
    return "yolo11n-pose.pt"


class CameraFallProcessor:
    """
    Asynchronous Fall Guard processor for a single camera.
    - Decoupled from camera ingestion (zero impact on camera FPS).
    - Uses OpenVINO accelerated YOLO pose inference.
    - Annotates skeletons, boxes, and posture state.
    - Emits snapshots and clips on fall detection.
    """
    def __init__(
        self,
        camera_id: str,
        target_fps: float = 10.0,
        imgsz: int = 480,
        on_fall_callback: Optional[Callable[[dict], None]] = None,
    ):
        self.camera_id = camera_id
        self.target_fps = target_fps
        self.min_interval = 1.0 / max(1.0, target_fps)
        self.imgsz = imgsz
        self.on_fall_callback = on_fall_callback

        self.enabled = False
        self.is_running = False
        self.status = "off"            # off | loading | ready | error
        self.last_inference_time = 0.0
        self.last_infer_ms = 0.0
        self.version = 0               # bumped on every state change (drives overlay pushes)
        self._frame_wh: Optional[Tuple[int, int]] = None

        # Configuration
        self.fall_cfg = FallCfg()
        self.output_cfg = OutputCfg(dir=str(ROOT_DIR / "output"))
        self.detector = FallDetector(self.fall_cfg, self.camera_id)
        self.sink = EventSink(self.camera_id, self.output_cfg)
        self.calibration_cache = CalibrationCache()

        # Threading
        self._in_queue = queue.Queue(maxsize=1)
        self._latest_annotations: Optional[dict] = None
        self._annot_lock = threading.Lock()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Shared/per-camera YOLO model
        self.model_path = get_best_model_path()
        self._model: Optional[YOLO] = None

    def start(self):
        if not self.is_running:
            self.is_running = True
            self._stop_event.clear()
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name=f"fall-ai-{self.camera_id}")
            self._worker_thread.start()

    def stop(self):
        self.is_running = False
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=0.1)
        try:
            self.sink.close()
        except Exception:
            pass

    def set_enabled(self, enabled: bool):
        self.enabled = enabled
        self.version += 1
        if enabled:
            self.start()

    def set_calibration(self, cfg: Optional[CubeCalibration]):
        self.calibration_cache.set_config(cfg)
        self.version += 1

    def get_calibration_dict(self) -> Optional[dict]:
        cfg = self.calibration_cache.get_config()
        return cfg.to_dict() if cfg is not None else None

    def accepts(self, now: Optional[float] = None) -> bool:
        """Cheap check for the camera thread: would submit_frame() take a frame right now?"""
        if not self.enabled or not self.is_running:
            return False
        return (now or time.time()) - self.last_inference_time >= self.min_interval

    def submit_frame(self, frame: np.ndarray, ts: float):
        """Called by camera thread. Submits frame if enough time passed since last run."""
        if not self.enabled or not self.is_running:
            return

        now = time.time()
        if now - self.last_inference_time < self.min_interval:
            return
        self._frame_wh = (frame.shape[1], frame.shape[0])

        # Try to place frame in queue, drop if queue full (never block camera thread)
        try:
            # Empty old frame if present
            try:
                self._in_queue.get_nowait()
            except queue.Empty:
                pass
            self._in_queue.put_nowait((frame.copy(), ts))
            self.last_inference_time = now
        except queue.Full:
            pass

    def _draw_calibration_hud(self, out: np.ndarray, solved: SolvedCalibration) -> None:
        """Draws a subtle calibrated 3D cube wireframe + X/Y/Z triad on the video."""
        c = solved.overlay_corners
        if len(c) != 8:
            return
        # Floor grid lines
        for p1, p2 in solved.overlay_grid:
            cv2.line(out, p1, p2, (70, 140, 140), 1, cv2.LINE_AA)

        # Floor quad
        for i in range(4):
            cv2.line(out, c[i], c[(i + 1) % 4], (220, 200, 40), 1, cv2.LINE_AA)
        # Top quad
        for i in range(4):
            cv2.line(out, c[4 + i], c[4 + ((i + 1) % 4)], (180, 120, 240), 1, cv2.LINE_AA)
        # Vertical pillars
        for i in range(4):
            cv2.line(out, c[i], c[4 + i], (240, 170, 60), 1, cv2.LINE_AA)

        # X (red), Y (green), Z (blue) origin triad
        ax = solved.overlay_axes
        o = ax["origin"]
        cv2.arrowedLine(out, o, ax["x"], (60, 60, 255), 2, cv2.LINE_AA, tipLength=0.18)
        cv2.arrowedLine(out, o, ax["y"], (60, 230, 80), 2, cv2.LINE_AA, tipLength=0.18)
        cv2.arrowedLine(out, o, ax["z"], (255, 160, 40), 2, cv2.LINE_AA, tipLength=0.18)
        cv2.putText(out, "X", ax["x"], cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 255), 1, cv2.LINE_AA)
        cv2.putText(out, "Y", ax["y"], cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 235, 100), 1, cv2.LINE_AA)
        cv2.putText(out, "Z", ax["z"], cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 60), 1, cv2.LINE_AA)

    def annotate_frame(self, frame: np.ndarray) -> np.ndarray:
        """Overlays calibrated 3D cube HUD, pose skeletons & fall alerts onto the frame."""
        h, w = frame.shape[:2]
        solved = self.calibration_cache.get_solved(w, h)
        show_cal_hud = solved is not None and solved.cfg.show_overlay

        if not self.enabled:
            if not show_cal_hud:
                return frame
            out = frame.copy()
            self._draw_calibration_hud(out, solved)
            return out

        with self._annot_lock:
            annot = self._latest_annotations

        if not annot or not annot.get("people"):
            if not show_cal_hud and not (self.enabled and solved is not None):
                return frame
            out = frame.copy()
            if show_cal_hud:
                self._draw_calibration_hud(out, solved)
            if self.enabled and solved is not None:
                cv2.putText(out, "3D REF", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (34, 211, 238), 1, cv2.LINE_AA)
            return out

        out = frame.copy()
        if show_cal_hud:
            self._draw_calibration_hud(out, solved)
        if solved is not None:
            cv2.putText(out, "3D REF", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (34, 211, 238), 1, cv2.LINE_AA)

        # Annotations are in the coordinates of the frame the model saw; scale to this frame.
        aw, ah = annot.get("wh") or (w, h)
        sx, sy = w / max(1, aw), h / max(1, ah)

        def _pt(p):
            return (int(p[0] * sx), int(p[1] * sy))

        for p in annot["people"]:
            state = p["state"]
            color = STATE_COLORS.get(state, GREY)
            box = p["box"]
            label = p["label"]

            x1, y1, x2, y2 = int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)
            # Clip bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            # Draw person bounding box
            thick = 3 if state != State.NORMAL else 2
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)

            # Draw local 3D up-reference gauge alongside person if calibrated
            up_ref = p.get("up_ref")
            if up_ref is not None:
                p_bot, p_top = _pt(up_ref[0]), _pt(up_ref[1])
                cv2.line(out, p_bot, p_top, (255, 210, 60), 1, cv2.LINE_AA)
                cv2.circle(out, p_bot, 3, (255, 210, 60), -1)

            # Draw Skeleton
            kpts = p.get("keypoints")
            if kpts is not None:
                # Draw bones
                for idx1, idx2 in SKELETON_PAIRS:
                    if idx1 < len(kpts) and idx2 < len(kpts):
                        pt1, conf1 = kpts[idx1]
                        pt2, conf2 = kpts[idx2]
                        if conf1 >= 0.4 and conf2 >= 0.4 and pt1[0] > 0 and pt2[0] > 0:
                            cv2.line(out, _pt(pt1), _pt(pt2), (255, 255, 0), 2, cv2.LINE_AA)

                # Draw joint points
                for pt, conf in kpts:
                    if conf >= 0.4 and pt[0] > 0:
                        cv2.circle(out, _pt(pt), 3, (0, 255, 255), -1)

            # Draw label banner
            if label:
                cv2.rectangle(out, (x1, max(0, y1 - 22)), (x1 + len(label) * 9 + 10, y1), color, -1)
                cv2.putText(out, label, (x1 + 4, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(out, label, (x1 + 4, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # Fall Alert Banner at top if any person is in FALLING or DOWN
        if annot.get("has_alert"):
            alert_text = "FALL DETECTED!"
            cv2.rectangle(out, (w // 2 - 140, 10), (w // 2 + 140, 48), (0, 0, 220), -1)
            cv2.putText(out, alert_text, (w // 2 - 120, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        return out

    # ---------- browser overlay (normalised 0..1 coordinates, drawn client-side) ----------
    def get_overlay(self) -> Optional[dict]:
        """People, skeletons and the 3D calibration HUD for the web UI. None when nothing to draw."""
        hud, calibrated = None, False
        wh = self._frame_wh
        if wh is None and self.calibration_cache.get_config() is not None:
            wh = (1280, 720)
        if wh is not None:
            solved = self.calibration_cache.get_solved(*wh)
            calibrated = solved is not None
            if solved is not None and solved.cfg.show_overlay:
                hud = _hud_overlay(solved)
        if not self.enabled:
            return {"on": False, "hud": hud} if hud else None

        with self._annot_lock:
            annot = self._latest_annotations
        people = []
        if annot and annot.get("people"):
            W, H = annot.get("wh") or wh or (1, 1)
            fx, fy = 1.0 / max(1, W), 1.0 / max(1, H)
            for p in annot["people"]:
                b = p["box"]
                kp = p.get("keypoints")
                up = p.get("up_ref")
                state = p["state"]
                people.append({
                    "id": p["track_id"],
                    "s": state.value if hasattr(state, "value") else str(state),
                    "b": [round(float(b[0]) * fx, 4), round(float(b[1]) * fy, 4),
                          round(float(b[2]) * fx, 4), round(float(b[3]) * fy, 4)],
                    "l": p.get("label") or "",
                    "k": [[round(float(pt[0]) * fx, 4), round(float(pt[1]) * fy, 4), round(float(c), 2)]
                          for pt, c in kp] if kp else None,
                    "u": [[round(float(up[0][0]) * fx, 4), round(float(up[0][1]) * fy, 4)],
                          [round(float(up[1][0]) * fx, 4), round(float(up[1][1]) * fy, 4)]] if up else None,
                })
        return {
            "on": True,
            "st": self.status,
            "alert": bool(annot and annot.get("has_alert")),
            "ref": calibrated,
            "people": people,
            "hud": hud,
        }

    def _worker_loop(self):
        log.info("[%s] Fall Guard AI worker started with model: %s", self.camera_id, self.model_path)
        self.status = "loading"
        self.version += 1
        try:
            from runtime_tuning import MODEL_LOAD_LOCK  # one model load at a time, process-wide

            with MODEL_LOAD_LOCK:
                self._model = YOLO(self.model_path)
                # The first call imports and compiles the OpenVINO backend: do it here, under the
                # lock, so "ready" means ready (a blank frame has no detections for the tracker).
                self._model.track(np.zeros((64, 64, 3), np.uint8), persist=True, tracker="bytetrack.yaml",
                                  conf=0.4, imgsz=self.imgsz, device="cpu", classes=[0], verbose=False)
        except Exception as e:
            log.error("[%s] Failed to load YOLO model: %s", self.camera_id, e)
            self.status = "error"
            self.version += 1
            self.is_running = False
            return
        self.status = "ready"
        self.version += 1

        while not self._stop_event.is_set():
            try:
                frame, ts = self._in_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            t_start = time.time()
            try:
                solved_cal = self.calibration_cache.get_solved(frame.shape[1], frame.shape[0])
                infer_frame = frame
                inv_mat = None

                # If camera has significant horizon roll (>= 15 deg), unroll inference frame
                # so YOLO Pose runs in an upright reference frame, then map detections back.
                if solved_cal is not None and abs(solved_cal.roll_deg) >= 15.0:
                    fh, fw = frame.shape[:2]
                    center = (fw * 0.5, fh * 0.5)
                    rot_mat = cv2.getRotationMatrix2D(center, -solved_cal.roll_deg, 1.0)
                    infer_frame = cv2.warpAffine(frame, rot_mat, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    inv_mat = cv2.invertAffineTransform(rot_mat)

                # Track pose keypoints
                results = self._model.track(
                    infer_frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=0.4,
                    imgsz=self.imgsz,
                    device="cpu",
                    classes=[0],  # Person class only
                    verbose=False,
                )

                if not results or len(results) == 0:
                    continue

                res = results[0]
                feats, raw_kpts_map = self._extract_features_from_res(res, ts, frame.shape, solved_cal, inv_mat)
                events = self.detector.process(feats, ts)

                # Push frame to event sink for pre/post-roll buffers
                self.sink.push_frame(ts, frame)

                has_alert = False
                for ev in events:
                    record = self.sink.emit(ev, frame) or {}
                    has_alert = True
                    if self.on_fall_callback:
                        details = dict(ev.details or {})
                        snap = record.get("snapshot")
                        if snap:
                            try:
                                details["snapshot"] = str(Path(snap).resolve().relative_to(ROOT_DIR))
                            except ValueError:
                                details["snapshot"] = snap
                        self.on_fall_callback({
                            "camera_id": self.camera_id,
                            "event_id": f"{int(ts)}_{ev.kind}_t{ev.track_id}",
                            "kind": ev.kind,
                            "severity": ev.severity.value,
                            "track_id": ev.track_id,
                            # ts above is stream time (a video file's own clock); the alert list
                            # shows when the alert was raised
                            "ts": time.time(),
                            "time_str": time.strftime("%H:%M:%S"),
                            "details": details,
                        })

                # Prepare UI annotation metadata
                people = []
                for st in self.detector.states.values():
                    l = st.last
                    if l is None or (ts - st.last_seen) > 1.5:
                        continue
                    if st.state in (State.FALLING, State.DOWN):
                        has_alert = True

                    # Find corresponding keypoints (in display frame coordinates)
                    kpts = raw_kpts_map.get(st.track_id)

                    up_ref = None
                    if l.calibrated and l.up_vec is not None and l.expected_h is not None:
                        bx = int(round((l.box[0] + l.box[2]) * 0.5))
                        by = int(round(l.box[3]))
                        tx = int(round(bx + l.up_vec[0] * l.expected_h))
                        ty = int(round(by + l.up_vec[1] * l.expected_h))
                        up_ref = ((bx, by), (tx, ty))

                    base_lbl = st.label()
                    if l.calibrated and l.norm_height is not None:
                        ang_s = f"{int(round(l.torso_angle))}d" if l.torso_angle is not None else "-"
                        h_pct = int(round(l.norm_height * 100))
                        tag = f"#{st.track_id} {ang_s} H:{h_pct}%"
                        lbl = f"{base_lbl} | {tag}" if base_lbl and base_lbl != "not armed" else tag
                    else:
                        lbl = base_lbl

                    people.append({
                        "track_id": st.track_id,
                        "state": st.state,
                        "box": l.box,
                        "label": lbl,
                        "keypoints": kpts,
                        "up_ref": up_ref,
                    })

                with self._annot_lock:
                    self._latest_annotations = {
                        "ts": ts,
                        "wh": (frame.shape[1], frame.shape[0]),
                        "people": people,
                        "has_alert": has_alert,
                    }
                self.last_infer_ms = (time.time() - t_start) * 1000
                self.version += 1

            except Exception as e:
                log.exception("[%s] Fall Guard inference error: %s", self.camera_id, e)
                time.sleep(0.1)

    def _extract_features_from_res(
        self,
        res,
        ts: float,
        shape: Tuple[int, ...],
        calibration: Optional[SolvedCalibration] = None,
        inv_mat: Optional[np.ndarray] = None,
    ):
        if res.boxes is None or res.boxes.id is None or res.keypoints is None:
            return [], {}
        ids = res.boxes.id.int().cpu().tolist()
        boxes = res.boxes.xyxy.cpu().numpy().copy()
        kxy = res.keypoints.xy.cpu().numpy().copy()
        kc = (
            res.keypoints.conf.cpu().numpy()
            if res.keypoints.conf is not None
            else np.ones(kxy.shape[:2], dtype=np.float32)
        )

        # Map rotated inference detections back to original frame coordinates if unrolled
        if inv_mat is not None:
            for i in range(len(ids)):
                pts = kxy[i].reshape(-1, 1, 2)
                valid_mask = (kxy[i][:, 0] > 0) | (kxy[i][:, 1] > 0)
                mapped = cv2.transform(pts, inv_mat).reshape(-1, 2)
                kxy[i][valid_mask] = mapped[valid_mask]
                x1, y1, x2, y2 = boxes[i]
                corners = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
                mc = cv2.transform(corners, inv_mat).reshape(-1, 2)
                boxes[i] = [float(np.min(mc[:, 0])), float(np.min(mc[:, 1])), float(np.max(mc[:, 0])), float(np.max(mc[:, 1]))]

        feats = []
        kpts_map = {}
        for i, tid in enumerate(ids):
            f = extract_features(
                ts=ts,
                track_id=tid,
                box=boxes[i],
                kxy=kxy[i],
                kconf=kc[i],
                kpt_conf=0.45,
                frame_wh=(shape[1], shape[0]),
                require_full_body=False,  # Set to False so seated/lying people remain tracked
                calibration=calibration,
            )
            feats.append(f)
            kpts_map[tid] = [(kxy[i][j], kc[i][j]) for j in range(len(kxy[i]))]
        return feats, kpts_map
