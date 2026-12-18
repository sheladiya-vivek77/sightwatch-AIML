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

Frames are timed by the stream: a video file's own clock (frame number / fps), a live camera's
arrival time. So a file is sampled on the same frames every time it plays.

With a GPU server (gpu_worker/, e.g. on Google Colab) every frame it can take is checked, not one
window every 1.3 s: each checked frame ends a clip of 16 frames still spaced 1/3 s apart (the
model's training rate), and each window's score is averaged with the windows 1.33 s and 2.67 s
before it (the same rule as above, applied at every frame). A frame travels once, as a 224x224 JPEG
(the model's input size); the worker keeps the camera's last few seconds of frames. Cameras and
video files get as many checks as the GPU and the link allow, and the video never waits. Settings ›
"Videos wait for every check" makes video files pause while the GPU catches up instead: every frame
is checked, so a file gives the same result every time it plays.
The CPU model is loaded only if the worker is unreachable (and the fallback is on).
"""
from __future__ import annotations

import bisect
import math
import os
import time
import uuid
import queue
import logging
import threading
from collections import deque
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent

NUM_FRAMES = 16
SAMPLE_FPS = 3.0
STEP = 4                 # run the model every 4 new samples (~1.3 s at 3 FPS)
SMOOTH_K = 3             # windows averaged for the smoothed score
PAD_SIZE = 360
CLIP_SPAN_S = (NUM_FRAMES - 1) / SAMPLE_FPS   # 5 s from a clip's first frame to its last
SMOOTH_SPACING_S = STEP / SAMPLE_FPS          # 1.33 s between the windows that are averaged

DEFAULT_THRESHOLD = float(os.getenv("VANDALISM_THRESHOLD", "0.8"))
ALERT_COOLDOWN_S = float(os.getenv("VANDALISM_COOLDOWN_S", "30"))
FLAG_HOLD_S = 4.0        # keep the on-screen red banner this long after the last hit
AI_FRAME_WIDTH = int(os.getenv("SW_AI_WIDTH", "960"))  # frames are shrunk to this width first

# --- GPU server ---
REMOTE_SIZE = 224         # frames travel at the model's input size, resized here as its processor would
# JPEG q99 with full-resolution colour, ~27 KB a frame. On 24 clips from 8 videos it moved the score
# by 0.004 on average (at most 0.014) from this PC's. q98: 0.007 (at most 0.059); q95 with JPEG's
# default half-resolution colour (~13 KB): 0.049, up to 0.34, nearly always upwards (false alerts).
REMOTE_JPEG_QUALITY = 99
# A dropped link is noticed sooner, by the connection's ping (~20 s). This is for a worker that is
# connected but slow: waiting beats resending, which would only pile more work onto it.
REMOTE_TIMEOUT_S = 60.0
DENSE_MAX_INFLIGHT = 24   # clips one camera may have in flight
DENSE_KEEP_S = CLIP_SPAN_S + 1.0   # frames kept for clips, in seconds before the newest frame
LIVE_CHOICE_S = 0.4       # live cameras: clip ends to choose from when a request slot frees
LIVE_INGEST_MAX = 8       # live cameras: frames waiting to be encoded (older ones are dropped)
HOLD_BACKLOG = 4          # video files: the video waits while this many frames wait for the GPU
CLIP_TOL_S = 0.05         # a clip needs a frame within this of 5 s before its last one
MAX_RETRIES = 3           # video files: tries per clip when the GPU server reports an error


def find_model_dir() -> Optional[Path]:
    candidates = []
    if os.getenv("VANDALISM_MODEL_DIR"):
        candidates.append(Path(os.getenv("VANDALISM_MODEL_DIR")))
    candidates += [ROOT_DIR / "models" / "vandalism_model", ROOT_DIR / "tests" / "vandalism_model"]
    for c in candidates:
        if (c / "config.json").exists() and (c / "model.safetensors").exists():
            return c
    return None


def ai_resize(frame: np.ndarray) -> np.ndarray:
    """Camera frame -> at most AI_FRAME_WIDTH wide (what the pose and vandalism models get)."""
    h, w = frame.shape[:2]
    if w <= AI_FRAME_WIDTH:
        return frame
    return cv2.resize(frame, (AI_FRAME_WIDTH, max(2, round(h * AI_FRAME_WIDTH / w))),
                      interpolation=cv2.INTER_AREA)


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


def remote_frame(frame_rgb: np.ndarray) -> np.ndarray:
    """A prepared (360x360 RGB) frame resized the way the model's processor resizes it (PIL
    bilinear to 224x224), so the GPU worker only has to normalise it."""
    from PIL import Image

    return np.asarray(Image.fromarray(frame_rgb).resize((REMOTE_SIZE, REMOTE_SIZE),
                                                        resample=Image.BILINEAR, reducing_gap=None))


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
        p = self.processor
        self._mean = torch.tensor(p.image_mean, dtype=torch.float32, device=self.device).view(1, 1, 3, 1, 1)
        self._std = torch.tensor(p.image_std, dtype=torch.float32, device=self.device).view(1, 1, 3, 1, 1)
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

    def predict_many(self, clips: List[List[np.ndarray]]) -> List[float]:
        """Several clips in one batch (the GPU worker). Frames of REMOTE_SIZE x REMOTE_SIZE (as
        remote_frame() makes them) skip the processor: its resize and centre crop leave them as
        they are, and its rescale + normalise is done here on the device. Other sizes go through
        the processor. Returns P(vandalism) per clip."""
        torch = self.torch
        square = all(f.shape[:2] == (REMOTE_SIZE, REMOTE_SIZE) for c in clips for f in c)
        if square:
            x = torch.from_numpy(np.stack([np.stack(c) for c in clips]))   # B, T, H, W, C uint8
            x = x.to(self.device).permute(0, 1, 4, 2, 3).float().div_(255.0)
            px = (x - self._mean) / self._std
        else:
            px = torch.cat([self.processor(list(c), return_tensors="pt")["pixel_values"]
                            for c in clips]).to(self.device)
        if self.device == "cuda":
            px = px.half()
        with self._lock, torch.inference_mode():
            logits = self.model(pixel_values=px).logits.float()
        return [float(v) for v in logits.softmax(-1)[:, self.vandal_idx].tolist()]


class _Ring:
    """A camera's recent frames for the GPU server: consecutive seqs, stream times, JPEGs."""

    def __init__(self) -> None:
        self.seq0 = 0
        self.t: List[float] = []
        self.jpg: List[bytes] = []

    def __len__(self) -> int:
        return len(self.t)

    def add(self, seq: int, t: float, jpg: bytes) -> None:
        if not self.t:
            self.seq0 = seq
        self.t.append(t)
        self.jpg.append(jpg)

    def evict_before(self, t_min: float) -> None:
        k = bisect.bisect_left(self.t, t_min)
        if k:
            del self.t[:k]
            del self.jpg[:k]
            self.seq0 += k

    def index(self, seq: int) -> Optional[int]:
        i = seq - self.seq0
        return i if 0 <= i < len(self.t) else None

    def nearest(self, t: float) -> int:
        i = bisect.bisect_left(self.t, t)
        if i == 0:
            return 0
        if i == len(self.t):
            return i - 1
        return i - 1 if t - self.t[i - 1] <= self.t[i] - t else i


class _Sent:
    """A clip in flight on the GPU server: its last frame's seq and time, and its 16 frames."""

    __slots__ = ("req", "seq", "t", "seqs", "gen", "done_at", "tries")

    def __init__(self, req, seq: int, t: float, seqs: List[int], gen: int) -> None:
        self.req, self.seq, self.t, self.seqs, self.gen = req, seq, t, seqs, gen
        self.done_at: Optional[float] = None
        self.tries = 0


class CameraVandalismProcessor:
    """Per-camera vandalism detector. Same submit/annotate interface as CameraFallProcessor."""

    def __init__(
        self,
        camera_id: str,
        threshold: float = DEFAULT_THRESHOLD,
        on_alert_callback: Optional[Callable[[dict], None]] = None,
    ):
        from gpu_worker.dense import Meter

        self.camera_id = camera_id
        self.threshold = threshold
        self.on_alert_callback = on_alert_callback
        self.source_is_file = False    # set by the camera: a video file may wait for the GPU server

        self.enabled = False
        self.is_running = False
        self.status = "off"            # off | loading | ready | waiting (for the GPU worker) | error
        self.error: Optional[str] = None
        self.backend: Optional[str] = None   # where scores are computed: "gpu" (worker) | "cpu"
        self.gpu_ms = 0.0                    # model time on the worker (last_infer_ms adds the network)
        self.checks = Meter()                # clips scored per second
        self.progress = 0                    # clips scored so far (a video file waits on this)

        # sampling on this PC: SAMPLE_FPS on the stream's clock, as the notebook does on frame numbers
        self._t0 = 0.0
        self._n = 0
        self._next_t: Optional[float] = None
        self._frames: deque = deque(maxlen=NUM_FRAMES)   # prepared RGB frames
        self._new_since_infer = 0
        self._last_frame_bgr: Optional[np.ndarray] = None
        self._in_queue: queue.Queue = queue.Queue(maxsize=1)
        self._scores: deque = deque(maxlen=SMOOTH_K)
        self._warned_ts = 0.0

        # every frame on the GPU server
        self._dense = False
        self._dlock = threading.Lock()
        self._gen = 0                        # bumped by reset(): answers for older clips are ignored
        self._ingest: deque = deque()        # (stream time, frame, shrunk frame or None) from the camera
        self._ring = _Ring()
        self._seq = 0
        self._todo: deque = deque()          # frame seqs whose clip has not been checked
        self._inflight: deque = deque()      # _Sent, in the order they were sent
        self._uploaded: set = set()          # frame seqs the worker holds for this camera ...
        self._sent_conn = -1                 # ... on this worker connection
        self._stream_key = f"{camera_id}-{uuid.uuid4().hex[:8]}"  # this camera's frame cache on the worker
        self._wake = threading.Event()
        self._share = None                   # clips in flight: this camera's share of the GPU server

        self.last_p = 0.0
        self.smoothed = 0.0
        self.last_infer_ms = 0.0
        self.version = 0               # bumped on every state change (drives overlay pushes)
        self._pushed = 0.0             # smoothed score of the last version bump
        self._hist_t: List[float] = []  # GPU: scored clips by end time, for the smoothing
        self._hist_p: List[float] = []
        self._shown_t = -math.inf      # end time of the newest clip on screen
        self._last_hit_ts = 0.0
        self._last_alert_t = -math.inf  # stream time of the last alert (cooldown)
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
        self._wake.set()

    def set_enabled(self, enabled: bool):
        self.enabled = enabled
        self.version += 1
        if enabled:
            self.start()
        else:
            self.reset()

    def reset(self):
        """Clear buffered frames, scores and the alert cooldown (video loop/restart or disable):
        each play of a video file is checked as if it were the first."""
        with self._state_lock:
            self._frames.clear()
            self._scores.clear()
            self._new_since_infer = 0
            self._next_t = None
            self.last_p = self.smoothed = self._pushed = 0.0
            self._last_hit_ts = 0.0
            self._last_alert_t = -math.inf
            self._hist_t.clear()
            self._hist_p.clear()
            self._shown_t = -math.inf
        with self._dlock:
            self._gen += 1
            self._ingest.clear()
            self._todo.clear()
            self._ring = _Ring()
        try:
            self._in_queue.get_nowait()
        except queue.Empty:
            pass
        self.version += 1
        self._wake.set()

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
    def _hold_mode(self) -> bool:
        """Every frame of a video file, the video waiting for the GPU server if need be (Settings ›
        "Videos wait for every check"; off by default: videos play smoothly)."""
        if not self.source_is_file:
            return False
        from gpu_worker.client import gpu

        return gpu.files_wait

    def _due(self, ts: float) -> bool:
        nxt = self._next_t
        return nxt is None or ts >= nxt - 1e-6 or ts < self._t0

    def _take(self, ts: float) -> None:
        """Next sample time: SAMPLE_FPS after the first, like the notebook's `nxt += fps / 3`. A gap
        longer than one interval (a stalled stream, a seek) starts the schedule again."""
        if self._next_t is None or ts < self._t0 or ts - self._next_t > 1.0 / SAMPLE_FPS:
            self._t0, self._n = ts, 0
        self._n += 1
        self._next_t = self._t0 + self._n / SAMPLE_FPS

    def accepts(self, ts: float) -> bool:
        """Would submit_frame() use this frame? (lets the camera skip work otherwise)"""
        return self.enabled and self.is_running and (self._dense or self._due(ts))

    def submit_frame(self, frame_bgr: np.ndarray, ts: float, small: Optional[np.ndarray] = None):
        """frame_bgr: the camera frame; ts: its stream time; small: the same frame already shrunk
        by ai_resize(), when the camera made one for another model."""
        if not self.enabled or not self.is_running:
            return
        if self._dense:
            with self._dlock:
                self._ingest.append((ts, frame_bgr, small))
                if not self._hold_mode():
                    while len(self._ingest) > LIVE_INGEST_MAX:
                        self._ingest.popleft()
            self._wake.set()
            return
        if not self._due(ts):
            return
        self._take(ts)
        small = ai_resize(frame_bgr) if small is None else small
        with self._state_lock:
            self._frames.append(prepare_frame(small))
            self._last_frame_bgr = small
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

    def holding(self) -> bool:
        """Should a video file wait before its next frame? (frames are waiting for the GPU server)"""
        if not self._dense or not self._hold_mode():
            return False
        return len(self._ingest) + len(self._todo) >= HOLD_BACKLOG

    def drained(self) -> bool:
        """Every frame handed over so far has been checked (or there is nothing to wait for)."""
        if not self._dense or not self._hold_mode():
            return True
        return not (self._ingest or self._todo or self._inflight)

    def skip_backlog(self) -> None:
        """The GPU server stopped answering: let the video go on without these frames."""
        with self._dlock:
            self._ingest.clear()
            self._todo.clear()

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
        from gpu_worker.client import gpu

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

            if be == "gpu":
                try:
                    self._run_dense(gpu, local_ready=local is not None)
                except Exception:
                    log.exception("[%s] vandalism checks on the GPU server failed", self.camera_id)
                    self._stop_event.wait(1.0)
                continue

            try:
                clip, ts = self._in_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not self.enabled or be is None:
                continue
            t0 = time.time()
            try:
                p = local.predict(clip)
                self.gpu_ms = 0.0
            except Exception:
                log.exception("[%s] vandalism inference failed", self.camera_id)
                self._stop_event.wait(1.0)
                continue
            self.last_infer_ms = (time.time() - t0) * 1000
            self.checks.add()
            self.progress += 1
            with self._state_lock:
                self._scores.append(p)
                smoothed = float(np.mean(self._scores))
                self.last_p, self.smoothed = p, smoothed
                snapshot = self._last_frame_bgr
            self.version += 1
            self._after_score(p, smoothed, ts, snapshot)

    # ---------- every frame on the GPU server ----------
    def _run_dense(self, gpu, local_ready: bool) -> None:
        """Check clips on the GPU server until it stops being the place to run them."""
        from gpu_worker.client import WorkerUnavailable
        from gpu_worker.dense import share

        with self._dlock:
            self._ingest.clear()
            self._todo.clear()
            self._ring = _Ring()
            self._dense = True
        with self._state_lock:
            self._hist_t.clear()
            self._hist_p.clear()
            self._shown_t = -math.inf
        self._uploaded = set()
        self._share = share("vandal", DENSE_MAX_INFLIGHT)
        self.checks.reset()
        try:
            while not self._stop_event.is_set() and self.enabled:
                if gpu.choose("vandal", local_ready=local_ready) != "gpu":
                    break
                self._wake.wait(0.05)
                self._wake.clear()
                self._dense_ingest()
                if not self._dense_collect(gpu):
                    break
                try:
                    self._dense_send(gpu)
                except WorkerUnavailable:
                    break
        finally:
            with self._dlock:
                self._dense = False
                self._ingest.clear()
                self._todo.clear()
                self._ring = _Ring()
            for s in self._inflight:
                gpu.abandon(s.req)
            self._inflight.clear()
            self._share.leave(self.camera_id)

    def _dense_ingest(self) -> None:
        """Encode the frames the camera handed over: each travels to the worker at most once."""
        from gpu_worker.protocol import encode_jpeg

        while True:
            with self._dlock:
                if not self._ingest:
                    return
                t, frame, small = self._ingest.popleft()
                gen = self._gen
            small = ai_resize(frame) if small is None else small
            sent = remote_frame(prepare_frame(small))
            jpg = encode_jpeg(cv2.cvtColor(sent, cv2.COLOR_RGB2BGR), REMOTE_JPEG_QUALITY, full_color=True)
            with self._dlock:
                r = self._ring
                if gen != self._gen or (len(r) and t <= r.t[-1]):
                    continue                     # reset meanwhile, or the clock went back
                seq = self._seq
                self._seq += 1
                r.add(seq, t, jpg)
                # keep the frames of clips still in flight: one the server fails is sent again
                oldest = min((s.t for s in self._inflight), default=t)
                r.evict_before(min(t, oldest) - DENSE_KEEP_S)
                self._todo.append(seq)
                self._last_frame_bgr = small
                if not self._hold_mode():        # live: only recent clip ends are worth checking
                    while self._todo:
                        i = r.index(self._todo[0])
                        if i is not None and r.t[i] >= t - LIVE_CHOICE_S:
                            break
                        self._todo.popleft()

    def _clip(self, i_end: int) -> Optional[List[int]]:
        """The 16 frames (seqs) of the clip ending at ring index i_end: 1/3 s apart, nearest frame
        to each instant. None while there are not yet 5 s of video before it (as in the notebook)."""
        r = self._ring
        t_end = r.t[i_end]
        if r.t[0] > t_end - CLIP_SPAN_S + CLIP_TOL_S:
            return None
        return [r.seq0 + r.nearest(t_end - (NUM_FRAMES - 1 - k) / SAMPLE_FPS) for k in range(NUM_FRAMES)]

    def _pick(self):
        """Next clip to check -> (end seq, end time, its 16 seqs), or None. Call with _dlock held.

        Video files: every frame, in order. Live cameras: the newest frame that needs the fewest new
        uploads, so a clip 1/3 s after one already sent shares 15 of its 16 frames with it."""
        r = self._ring
        if not len(r):
            return None
        if self._hold_mode():
            while self._todo:
                seq = self._todo.popleft()
                i = r.index(seq)
                seqs = None if i is None else self._clip(i)
                if seqs is not None:
                    return seq, r.t[i], seqs
            return None
        best = None
        newest = r.t[-1]
        for seq in reversed(self._todo):
            i = r.index(seq)
            if i is None or r.t[i] < newest - LIVE_CHOICE_S:
                break
            seqs = self._clip(i)
            if seqs is None:
                continue
            missing = len({s for s in seqs if s not in self._uploaded})
            if best is None or missing < best[0]:
                best = (missing, seq, r.t[i], seqs)
                if missing <= 1:
                    break
        if best is None:
            return None
        self._todo.remove(best[1])
        return best[1:]

    def _dense_send(self, gpu) -> None:
        while len(self._inflight) < self._share.allowed(self.camera_id, len(self._inflight)):
            with self._dlock:
                pick = self._pick()
                if pick is None:
                    return
                seq, t, seqs = pick
                gen = self._gen
            sent = _Sent(None, seq, t, seqs, gen)
            if self._send_clip(gpu, sent):
                self._inflight.append(sent)

    def _send_clip(self, gpu, s: _Sent) -> bool:
        """Send a clip; its frames the worker does not hold yet travel with it. False when its
        frames are gone (the video looped meanwhile). Raises WorkerUnavailable."""
        with self._dlock:
            r = self._ring
            if s.gen != self._gen or any(r.index(q) is None for q in s.seqs):
                return False
            if gpu.conn_id != self._sent_conn:   # new connection: the worker has none of our frames
                self._sent_conn, self._uploaded = gpu.conn_id, set()
            new = [q for q in dict.fromkeys(s.seqs) if q not in self._uploaded]
            blobs = [r.jpg[q - r.seq0] for q in new]
            keep_from = r.seq0
        req = gpu.submit("vandal", blobs, ttl=REMOTE_TIMEOUT_S, key=self._stream_key,
                         seqs=s.seqs, new=new, keep_from=keep_from)
        s.req, s.done_at = req, None
        self._uploaded.update(new)
        if len(self._uploaded) > 4 * (len(r) + NUM_FRAMES):
            self._uploaded = {q for q in self._uploaded if q >= keep_from}
        req.future.add_done_callback(lambda _f, s=s, req=req: self._answered(s, req))
        return True

    def _answered(self, sent: _Sent, req) -> None:
        if sent.req is req:                      # not a late answer to an earlier try
            sent.done_at = time.monotonic()
        self._wake.set()

    def _resend(self, gpu, s: _Sent) -> bool:
        """Video files: send a clip the worker failed again, in its place (later answers wait for
        it), so a hiccup on the server does not change the results. False: give up on the clip."""
        if s.gen != self._gen or not self._hold_mode() or s.tries >= MAX_RETRIES:
            return False
        s.tries += 1
        return self._send_clip(gpu, s)

    def _dense_collect(self, gpu) -> bool:
        """Apply the answers in the order the clips were sent. False when the connection dropped."""
        from gpu_worker.client import WorkerError, WorkerUnavailable

        now = time.monotonic()
        while self._inflight:
            s = self._inflight[0]
            res = None
            if s.done_at is None:
                if now - s.req.sent < REMOTE_TIMEOUT_S:
                    return True
                gpu.abandon(s.req)                       # no answer
            else:
                try:
                    res = gpu.result(s.req)
                except WorkerUnavailable:
                    return False
                except WorkerError as e:
                    self._warn_remote(e)
                    if e.code == "missing":              # the worker lost our frames: send them again
                        self._uploaded = set()
            if res is None:                              # failed: again in its place, or give up on it
                self._share.on_failure()
                try:
                    if self._resend(gpu, s):
                        continue
                except WorkerUnavailable:
                    return False
                self._inflight.popleft()
                continue
            self._inflight.popleft()
            latency = s.done_at - s.req.sent
            waited = res.get("q")                    # s in the worker's queue (newer workers say)
            self._share.on_answer(latency, None if waited is None else float(waited) / 1000)
            if s.gen != self._gen:
                continue
            self.last_infer_ms = latency * 1000
            self.gpu_ms = float(res.get("ms") or 0.0)
            self.checks.add()
            self.progress += 1
            self._on_dense_score(float(res["p"]), s.t)
        return True

    def _score_near(self, t: float) -> Optional[float]:
        """Score of the checked clip ending nearest to t (within half the smoothing spacing)."""
        ht = self._hist_t
        i = bisect.bisect_left(ht, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(ht) and abs(ht[j] - t) <= SMOOTH_SPACING_S / 2:
                if best is None or abs(ht[j] - t) < abs(ht[best] - t):
                    best = j
        return None if best is None else self._hist_p[best]

    def _on_dense_score(self, p: float, t: float) -> None:
        """A clip ending at stream time t scored p: average it with the clips 1.33 s and 2.67 s
        before it, the notebook's rule (3 windows, STEP samples apart) at every frame."""
        with self._state_lock:
            ht, hp = self._hist_t, self._hist_p
            i = bisect.bisect_left(ht, t)
            ht.insert(i, t)
            hp.insert(i, p)
            cut = bisect.bisect_left(ht, ht[-1] - SMOOTH_K * SMOOTH_SPACING_S - 1.0)
            if cut:
                del ht[:cut]
                del hp[:cut]
            vals = [p]
            for k in range(1, SMOOTH_K):
                q = self._score_near(t - k * SMOOTH_SPACING_S)
                if q is not None:
                    vals.append(q)
            smoothed = float(np.mean(vals))
            if t < self._shown_t:                # an older clip answered late: history only
                return
            self._shown_t = t
            self.last_p, self.smoothed = p, smoothed
            snapshot = self._last_frame_bgr
        thr = self.threshold
        if abs(smoothed - self._pushed) >= 0.005 or (smoothed >= thr) != (self._pushed >= thr):
            self._pushed = smoothed
            self.version += 1
        self._after_score(p, smoothed, t, snapshot)

    def _warn_remote(self, e: Exception):
        now = time.time()
        if now - self._warned_ts >= 30:
            self._warned_ts = now
            log.warning("[%s] vandalism check on the GPU server failed: %s", self.camera_id, e)

    def _after_score(self, p: float, smoothed: float, t: float, snapshot: Optional[np.ndarray]) -> None:
        """Flag and alert. t: the clip's stream time (the alert cooldown runs on it, so a video
        file alerts at the same moments every time it plays)."""
        if smoothed < self.threshold:
            return
        now = time.time()
        self._last_hit_ts = now
        if t - self._last_alert_t < ALERT_COOLDOWN_S:
            return
        self._last_alert_t = t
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
                "smoothed_p": round(smoothed, 3),
                "threshold": self.threshold,
                "snapshot": snap_path,
            },
        }
        log.warning("[%s] VANDALISM suspected (smoothed p=%.2f)", self.camera_id, smoothed)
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
