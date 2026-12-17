"""
Live vandalism detection with the fine-tuned VideoMAE model (see the Colab notebook
`vandalism_videomae_runs`).

The pipeline mirrors the notebook's `scan_video()` exactly so live scores match what
was measured offline:
  - sample frames at SAMPLE_FPS (3 FPS, same rate as the Kaggle training frames)
  - pad each frame to a 360x360 square (no cropping of wide/portrait video), BGR -> RGB
  - every STEP new samples, classify the latest NUM_FRAMES (16) frames
  - smooth P(vandalism) over the last 3 windows; alert when smoothed >= threshold

One model instance is shared by all cameras (it is ~345 MB). Each camera has its own
worker thread and a 1-slot queue, so a slow CPU only drops windows, never blocks video.

With a GPU worker connected (gpu_worker/, e.g. on Google Colab) the clips are classified there
instead: each sampled frame is sent once as a JPEG and the worker keeps the camera's last 16.
The CPU model is loaded only if the worker is unreachable (and the fallback is on).
"""
from __future__ import annotations

import os
import time
import uuid
import queue
import logging
import threading
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent

NUM_FRAMES = 16
SAMPLE_FPS = 3.0
STEP = 4                 # run the model every 4 new samples (~1.3 s at 3 FPS)
SMOOTH_K = 3             # windows averaged for the smoothed score
PAD_SIZE = 360

DEFAULT_THRESHOLD = float(os.getenv("VANDALISM_THRESHOLD", "0.8"))
ALERT_COOLDOWN_S = float(os.getenv("VANDALISM_COOLDOWN_S", "30"))
FLAG_HOLD_S = 4.0        # keep the on-screen red banner this long after the last hit
REMOTE_JPEG_QUALITY = 90  # frames sent to the GPU worker (360x360, ~20 KB each)
# A dropped link is noticed sooner, by the connection's ping (~20 s). This is for a worker that is
# connected but slow: waiting beats resending, which would only pile more work onto it.
REMOTE_TIMEOUT_S = 60.0


def find_model_dir() -> Optional[Path]:
    candidates = []
    if os.getenv("VANDALISM_MODEL_DIR"):
        candidates.append(Path(os.getenv("VANDALISM_MODEL_DIR")))
    candidates += [ROOT_DIR / "models" / "vandalism_model", ROOT_DIR / "tests" / "vandalism_model"]
    for c in candidates:
        if (c / "config.json").exists() and (c / "model.safetensors").exists():
            return c
    return None


def pad_square(f: np.ndarray, size: int = PAD_SIZE) -> np.ndarray:
    """Same as the notebook: letterbox a frame into a black square without cropping."""
    h, w = f.shape[:2]
    s = size / max(h, w)
    f = cv2.resize(f, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), np.uint8)
    top, left = (size - f.shape[0]) // 2, (size - f.shape[1]) // 2
    canvas[top:top + f.shape[0], left:left + f.shape[1]] = f
    return canvas


def prepare_frame(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(pad_square(frame_bgr), cv2.COLOR_BGR2RGB)


class VandalismModel:
    """Process-wide shared VideoMAE classifier. Thread-safe; loads lazily."""

    _instance: Optional["VandalismModel"] = None
    _instance_lock = threading.Lock()

    @classmethod
    def get(cls) -> "VandalismModel":
        from runtime_tuning import MODEL_LOAD_LOCK  # one model load at a time, process-wide

        with MODEL_LOAD_LOCK, cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self, model_dir: Optional[Path] = None):
        import torch
        from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

        model_dir = model_dir or find_model_dir()
        if model_dir is None:
            raise FileNotFoundError(
                "Vandalism model not found. Put config.json, model.safetensors and "
                "preprocessor_config.json in models/vandalism_model/ or set VANDALISM_MODEL_DIR.")
        from runtime_tuning import configure_torch

        configure_torch(torch)
        self.torch = torch
        self.model_dir = model_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = VideoMAEImageProcessor.from_pretrained(str(model_dir))
        model = VideoMAEForVideoClassification.from_pretrained(str(model_dir))
        model = model.to(self.device).eval()
        if self.device == "cuda":
            model = model.half()
        self.model = model
        self.vandal_idx = int(model.config.label2id.get("vandalism", 1))
        self._lock = threading.Lock()
        log.info("Vandalism model loaded from %s on %s", model_dir, self.device)

    def predict(self, frames_rgb: List[np.ndarray]) -> float:
        """frames_rgb: NUM_FRAMES RGB uint8 frames (already pad_square'd). Returns P(vandalism)."""
        torch = self.torch
        px = self.processor(list(frames_rgb), return_tensors="pt")["pixel_values"].to(self.device)
        if self.device == "cuda":
            px = px.half()
        with self._lock, torch.inference_mode():
            logits = self.model(pixel_values=px).logits.float()
        return float(logits.softmax(-1)[0, self.vandal_idx].item())


class CameraVandalismProcessor:
    """Per-camera vandalism detector. Same submit/annotate interface as CameraFallProcessor."""

    def __init__(
        self,
        camera_id: str,
        threshold: float = DEFAULT_THRESHOLD,
        on_alert_callback: Optional[Callable[[dict], None]] = None,
    ):
        self.camera_id = camera_id
        self.threshold = threshold
        self.on_alert_callback = on_alert_callback

        self.enabled = False
        self.is_running = False
        self.status = "off"            # off | loading | ready | waiting (for the GPU worker) | error
        self.error: Optional[str] = None
        self.backend: Optional[str] = None   # where scores are computed: "gpu" (worker) | "cpu"
        self.gpu_ms = 0.0                    # model time on the worker (last_infer_ms adds the network)

        self._frames: deque = deque(maxlen=NUM_FRAMES)   # (seq, prepared RGB frame)
        self._seq = 0
        self._stream_key = f"{camera_id}-{uuid.uuid4().hex[:8]}"  # this camera's frame cache on the worker
        self._sent_seqs: set = set()         # frames the worker holds for this camera
        self._sent_conn = -1                 # ... on this worker connection
        self._jpegs: Dict[int, bytes] = {}
        self._warned_ts = 0.0
        self._new_since_infer = 0
        self._last_sample_ts = 0.0
        self._last_frame_bgr: Optional[np.ndarray] = None
        self._in_queue: queue.Queue = queue.Queue(maxsize=1)
        self._scores: deque = deque(maxlen=SMOOTH_K)

        self.last_p = 0.0
        self.smoothed = 0.0
        self.last_infer_ms = 0.0
        self.version = 0               # bumped on every state change (drives overlay pushes)
        self._last_hit_ts = 0.0
        self._last_alert_ts = 0.0
        self._state_lock = threading.Lock()

        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    # ---------- lifecycle ----------
    def start(self):
        if not self.is_running:
            self.is_running = True
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop, daemon=True, name=f"vandal-ai-{self.camera_id}")
            self._worker_thread.start()

    def stop(self):
        self.is_running = False
        self._stop_event.set()

    def set_enabled(self, enabled: bool):
        self.enabled = enabled
        self.version += 1
        if enabled:
            self.start()
        else:
            self.reset()

    def reset(self):
        """Clear buffered frames and scores (e.g. on video loop/restart or disable)."""
        with self._state_lock:
            self._frames.clear()
            self._scores.clear()
            self._new_since_infer = 0
            self.last_p = self.smoothed = 0.0
            self._last_hit_ts = 0.0
        self.version += 1

    def get_info(self) -> dict:
        return {
            "vandalism_enabled": self.enabled,
            "vandalism_status": self.status if self.enabled else "off",
            "vandalism_error": self.error,
            "vandalism_p": round(self.smoothed, 3),
            "vandalism_threshold": self.threshold,
            "vandalism_infer_ms": round(self.last_infer_ms),
            "vandalism_backend": self.backend if self.enabled else None,
        }

    def get_overlay(self) -> Optional[dict]:
        """Compact state for the web UI (drawn client-side)."""
        if not self.enabled:
            return None
        return {
            "st": self.status,
            "p": round(self.smoothed, 3),
            "thr": self.threshold,
            "flag": self.is_flagged(),
            "ms": round(self.last_infer_ms),
            "err": self.error,
            "be": self.backend,
        }

    # ---------- camera thread side (must stay cheap) ----------
    def accepts(self, ts: float) -> bool:
        """Would submit_frame() sample this frame? (lets the camera skip resizing otherwise)"""
        return self.enabled and self.is_running and ts - self._last_sample_ts >= 1.0 / SAMPLE_FPS

    def submit_frame(self, frame_bgr: np.ndarray, ts: float):
        if not self.enabled or not self.is_running:
            return
        if ts - self._last_sample_ts < 1.0 / SAMPLE_FPS:
            return
        self._last_sample_ts = ts
        with self._state_lock:
            self._frames.append((self._seq, prepare_frame(frame_bgr)))
            self._seq += 1
            self._last_frame_bgr = frame_bgr
            self._new_since_infer += 1
            ready = len(self._frames) == NUM_FRAMES and self._new_since_infer >= STEP
            clip = list(self._frames) if ready else None
            if ready:
                self._new_since_infer = 0
        if clip is not None:
            try:
                self._in_queue.get_nowait()       # drop a stale window if the model is behind
            except queue.Empty:
                pass
            try:
                self._in_queue.put_nowait((clip, ts))
            except queue.Full:
                pass

    def _flag_hold_s(self) -> float:
        # A new score arrives every max(STEP / SAMPLE_FPS, inference time) seconds, and CPU
        # inference can take several seconds: hold the flag past that gap or the banner blinks.
        return max(FLAG_HOLD_S, 1.5 * max(STEP / SAMPLE_FPS, self.last_infer_ms / 1000) + 1.0)

    def is_flagged(self, now: Optional[float] = None) -> bool:
        """Up while the latest score is over the threshold (until the next score is due), and
        for at least FLAG_HOLD_S after the last hit so a short hit is still seen."""
        if not self.enabled:
            return False
        now = now or time.time()
        hold = self._flag_hold_s() if self.smoothed >= self.threshold else FLAG_HOLD_S
        return now - self._last_hit_ts < hold

    def annotate_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return frame
        out = frame.copy()
        h, w = out.shape[:2]
        scale = max(0.5, min(1.6, w / 1280))
        thick = max(1, int(round(2 * scale)))
        if self.is_flagged():
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 230), max(4, int(8 * scale)))
            text = f"VANDALISM SUSPECTED  {self.smoothed:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, thick)
            x, y = (w - tw) // 2, int(64 * scale)
            cv2.rectangle(out, (x - 12, y - th - 12), (x + tw + 12, y + 12), (0, 0, 220), -1)
            cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255),
                        thick, cv2.LINE_AA)
        else:
            if self.status == "ready":
                text, color = f"Vandalism AI  p={self.smoothed:.2f}", (200, 200, 200)
            elif self.status == "loading":
                text, color = "Vandalism AI  loading model...", (11, 158, 245)
            elif self.status == "waiting":
                text, color = "Vandalism AI  waiting for GPU server...", (11, 158, 245)
            elif self.status == "error":
                text, color = "Vandalism AI  ERROR (see logs)", (60, 60, 255)
            else:
                text, color = "Vandalism AI", (200, 200, 200)
            # Top-centre: the tile's name (left) and action buttons (right) cover the corners.
            fs, ft = 0.65 * scale, max(1, int(round(1.5 * scale)))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
            pad = int(8 * scale)
            x, y = (w - tw) // 2, int(40 * scale)
            cv2.rectangle(out, (x - pad, y - th - pad), (x + tw + pad, y + pad), (20, 20, 20), -1)
            cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, ft, cv2.LINE_AA)
        return out

    # ---------- inference thread ----------
    def _set_status(self, status: str, error: Optional[str] = None):
        if status != self.status or error != self.error:
            self.status, self.error = status, error
            self.version += 1

    def _worker_loop(self):
        from gpu_worker.client import WorkerError, WorkerUnavailable, gpu

        local: Optional[VandalismModel] = None     # this PC's model: loaded only when it is needed
        local_error: Optional[str] = None
        self._set_status("loading")
        while not self._stop_event.is_set():
            if not self.enabled:
                self._stop_event.wait(0.5)
                continue
            be = gpu.choose("vandal", local_ready=local is not None)
            if be == "cpu" and local is None:
                if local_error is None:
                    self._set_status("loading")
                    try:
                        local = VandalismModel.get()
                    except Exception as e:  # missing torch/transformers/model files
                        log.exception("[%s] vandalism model failed to load", self.camera_id)
                        local_error = str(e)
                        if not gpu.configured:      # nothing else to run on
                            self._set_status("error", local_error)
                            self.is_running = False
                            return
                    continue                        # decide again: the worker may be back by now
                be = None
            if be is None:
                self._set_status("waiting", local_error)
            else:
                self.backend = be
                self._set_status("ready")

            try:
                clip, ts = self._in_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not self.enabled or be is None:
                continue
            t0 = time.time()
            try:
                if be == "gpu":
                    p = self._predict_remote(gpu, clip)
                else:
                    p = local.predict([f for _, f in clip])
                    self.gpu_ms = 0.0
            except (WorkerUnavailable, WorkerError) as e:
                self._warn_remote(e)
                continue
            except Exception:
                log.exception("[%s] vandalism inference failed", self.camera_id)
                self._stop_event.wait(1.0)
                continue
            self.last_infer_ms = (time.time() - t0) * 1000
            self._on_score(p)

    def _predict_remote(self, gpu, clip) -> float:
        """Classify the clip on the GPU worker, sending only the frames it does not hold yet."""
        from gpu_worker.client import WorkerError
        from gpu_worker.protocol import encode_jpeg

        frames = dict(clip)
        seqs = [s for s, _ in clip]
        self._jpegs = {s: b for s, b in self._jpegs.items() if s in frames}
        for attempt in range(2):
            if gpu.conn_id != self._sent_conn:      # new connection: the worker has none of our frames
                self._sent_conn, self._sent_seqs = gpu.conn_id, set()
            new = [s for s in seqs if s not in self._sent_seqs]
            blobs = []
            for s in new:
                jpg = self._jpegs.get(s)
                if jpg is None:
                    jpg = self._jpegs[s] = encode_jpeg(cv2.cvtColor(frames[s], cv2.COLOR_RGB2BGR),
                                                       REMOTE_JPEG_QUALITY)
                blobs.append(jpg)
            try:
                res = gpu.call("vandal", blobs, timeout=REMOTE_TIMEOUT_S,
                               key=self._stream_key, seqs=seqs, new=new)
            except WorkerError as e:
                self._sent_seqs = set()
                if e.code == "missing" and attempt == 0:
                    continue                        # the worker lost our frames: send the whole clip
                raise
            except Exception:
                self._sent_seqs = set()
                raise
            self._sent_seqs = set(seqs)
            self.gpu_ms = float(res.get("ms") or 0.0)
            return float(res["p"])
        raise WorkerError("the worker did not keep the clip's frames", "missing")

    def _warn_remote(self, e: Exception):
        now = time.time()
        if now - self._warned_ts >= 30:
            self._warned_ts = now
            log.warning("[%s] vandalism check on the GPU server failed: %s", self.camera_id, e)

    def _on_score(self, p: float):
        now = time.time()
        with self._state_lock:
            self._scores.append(p)
            self.last_p = p
            self.smoothed = float(np.mean(self._scores))
            snapshot = self._last_frame_bgr
        self.version += 1
        if self.smoothed < self.threshold:
            return
        self._last_hit_ts = now
        if now - self._last_alert_ts < ALERT_COOLDOWN_S:
            return
        self._last_alert_ts = now
        snap_path = self._save_snapshot(snapshot, now)
        alert = {
            "camera_id": self.camera_id,
            "event_id": f"vandal_{self.camera_id}_{int(now * 1000)}",
            "kind": "vandalism",
            "severity": "alert",
            "track_id": None,
            "ts": now,
            "time_str": time.strftime("%H:%M:%S", time.localtime(now)),
            "details": {
                "p_vandalism": round(p, 3),
                "smoothed_p": round(self.smoothed, 3),
                "threshold": self.threshold,
                "snapshot": snap_path,
            },
        }
        log.warning("[%s] VANDALISM suspected (smoothed p=%.2f)", self.camera_id, self.smoothed)
        if self.on_alert_callback:
            try:
                self.on_alert_callback(alert)
            except Exception:
                log.exception("[%s] vandalism alert callback failed", self.camera_id)

    def _save_snapshot(self, frame: Optional[np.ndarray], now: float) -> Optional[str]:
        if frame is None:
            return None
        try:
            out_dir = ROOT_DIR / "output" / "vandalism" / self.camera_id
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / time.strftime("%Y%m%d_%H%M%S.jpg", time.localtime(now))
            cv2.imwrite(str(path), frame)
            return str(path.relative_to(ROOT_DIR))
        except Exception:
            log.exception("[%s] could not save vandalism snapshot", self.camera_id)
            return None
