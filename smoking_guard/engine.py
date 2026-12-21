"""
Smoking detection with person crops, ported from the Colab notebooks `vms_smoking_train` and
`smoking_detector_final` (CropScorer + SmokingDetector, bundle smoking_crop_v1.0) and the "Incident detection - model accuracy report" (14 Dec 2026).

Pipeline (identical to the notebook's `score_clip`):
  1. YOLO11s finds people (COCO class 0, conf 0.35, imgsz 960) on the FULL-resolution frame.
  2. People shorter than 48 px are skipped.
  3. Crop the upper 60% of each person box (+15% width each side), pad to a square.
  4. SigLIP so400m-patch14-384:
       zero-shot  = softmax share of 5 "smoking" prompts vs 8 "ordinary" prompts
       classifier = logistic regression on the SigLIP image embedding (trained on our crops)
       combined   = (zero-shot + classifier) / 2
  5. Frame score = the most smoking-looking person. One frame every 2 s.
     Clip score (score_clip, the alert filter) = 2-frame rolling mean of the frame scores.
     Live cameras and video files instead follow each person and alert only when the same person
     looks like smoking more than once (smoking_guard/tracking.py).

Thresholds come from the newest bundle's config.json in models/smoking_crop_v*/ (env vars override):
  - v1.1 (current): detector combined >= 0.74, alert filter zero-shot >= 0.65
                    (tuned on the Linden Houses unseen-site test, 15 Dec 2026)
  - v1.0          : 0.75 / 0.85 (the 14 Dec accuracy report)
If the trained classifier file is missing, the detector falls back to zero-shot only at 0.95
(the report's best-F1 zero-shot threshold).

Frames are timed by the stream: a video file's own clock (frame number / fps), a live camera's
arrival time. So a file is sampled on the same frames every time it plays.

With a GPU server (gpu_worker/, e.g. on Google Colab) steps 1-4 run there, on every frame it can take
instead of one every 2 s; scores, thresholds and alerts stay here. The per-person rule works
on the stream's clock, so it means the same at any checking rate. Frames of 1080p and up travel as the
detector-size frame (960 px, what YOLO shrinks them to anyway), then the people's upper-body crops cut
here from the full-resolution frame: a third of the bytes of the whole frame, the same pixels for the
models. Cameras and video files get as many frames as the GPU and the link allow, and the video never
waits. Settings › "Videos wait for every check" makes video files pause while the GPU catches up
instead: every frame is checked, so a file gives the same result every time it plays. The CPU models
are loaded only if the worker is unreachable (and the fallback is on).
"""
from __future__ import annotations

import math
import os
import time
import queue
import logging
import threading
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .tracking import SmokingRule

log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
def _default_model_dir() -> Path:
    """Newest versioned bundle (notebook section 7: classifier.joblib + config.json), else the old v1 file."""
    m = ROOT_DIR / "models"
    import re
    # version-aware: v1.10 sorts after v1.9
    bundles = sorted(m.glob("smoking_crop_v*/config.json"),
                     key=lambda p: [int(x) for x in re.findall(r"\d+", p.parent.name)])
    return bundles[-1].parent if bundles else m / "smoking_crop_v1"


MODEL_DIR = Path(os.getenv("SMOKING_MODEL_DIR") or _default_model_dir())

SIGLIP_ID = os.getenv("SMOKING_SIGLIP", "google/siglip-so400m-patch14-384")
YOLO_WEIGHTS = "yolo11s.pt"
DET_CONF = 0.35
DET_IMGSZ = 960
MIN_PERSON_H = 48
SAMPLE_FPS = 3
EVERY_S = 2.0            # one scored frame every 2 s (notebook: k % 6 at 3 fps)
ROLL = 2                 # rolling mean over 2 scored frames

def _bundle_thresholds():
    try:
        import json
        t = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))["thresholds"]
        return float(t["detector_combined"]), float(t["alert_filter_zero_shot"])
    except Exception:
        return 0.75, 0.85   # report's operating points


_THR = _bundle_thresholds()
# env vars override the thresholds saved in the bundle's config.json
COMBO_DETECT = float(os.getenv("SMOKING_THRESHOLD") or _THR[0])
ZS_FILTER = float(os.getenv("SMOKING_FILTER_THRESHOLD") or _THR[1])
ZS_ONLY_DETECT = 0.95    # fallback detector threshold when the trained classifier is missing
ALERT_COOLDOWN_S = float(os.getenv("SMOKING_COOLDOWN_S", "60"))
FLAG_HOLD_S = 5.0
# Frames for the GPU worker: whole (JPEG q85), or from 1080p up the detector-size frame (q85,
# ~160 KB) + upper-body crops (q95, ~32 KB each). Higher quality does not bring the scores closer to
# this PC's: the person boxes move a little with any re-encoding, so the frame score moves ~0.02 on
# average at q85, q95 and q95 with full-resolution colour alike; the crops' quality moves it ~0.01.
REMOTE_JPEG_QUALITY = 85
REMOTE_TIMEOUT_S = 60.0    # see vandalism_guard: waiting beats resending to a slow worker
REMOTE_CROP_QUALITY = 95   # upper-body crops (two-step upload)
TWO_STEP_MAX_SCALE = 0.6   # frames YOLO shrinks to 60% or less (1080p: 50%) travel as small frame + crops
DENSE_MAX_INFLIGHT = 12    # frames one camera may have in flight on the GPU server
HOLD_BACKLOG = 2           # video files: the video waits while this many frames wait for the GPU
MAX_RETRIES = 3            # video files: tries per frame when the GPU server reports an error

POS = ["a security camera photo of a person smoking a cigarette",
       "a person holding a lit cigarette to their mouth",
       "a person vaping with an electronic cigarette",
       "a person exhaling cigarette smoke",
       "a person smoking a joint"]
NEG = ["a security camera photo of a person standing",
       "a person walking",
       "a person talking on a mobile phone",
       "a person drinking from a cup or bottle",
       "a person touching or scratching their face",
       "a person eating",
       "a person wearing a face mask",
       "a person carrying a bag"]


# ---------------- helpers (same as the notebook) ----------------
def pad_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    c = np.zeros((s, s, 3), np.uint8)
    c[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return c


def upper_body(frame_bgr: np.ndarray, box) -> np.ndarray:
    """Top ~60% of the person box, slightly wider, from the full-resolution frame (RGB)."""
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx1, cx2 = max(0, int(x1 - 0.15 * w)), min(W, int(x2 + 0.15 * w))
    cy1, cy2 = max(0, int(y1 - 0.05 * h)), min(H, int(y1 + 0.60 * h))
    return cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)


def det_size(w: int, h: int) -> Tuple[int, int, float]:
    """(width, height, scale) YOLO's letterbox shrinks a w x h frame to at imgsz DET_IMGSZ (it uses
    Python's round() and cv2.INTER_LINEAR). Frames already that small are left as they are."""
    r = min(DET_IMGSZ / h, DET_IMGSZ / w)
    if r >= 1.0:
        return w, h, 1.0
    return max(round(w * r), 1), max(round(h * r), 1), r


def _find_yolo() -> str:
    for p in [ROOT_DIR / "models" / YOLO_WEIGHTS, MODEL_DIR / YOLO_WEIGHTS]:
        if p.exists():
            return str(p)
    return YOLO_WEIGHTS  # ultralytics downloads it


def _load_classifier():
    """Returns (coef, intercept) or None.
    Uses the .npz weight export (no scikit-learn needed). If a newer .joblib from Colab is
    dropped in, it is re-exported to .npz automatically (needs scikit-learn once).
    Supports the versioned bundle (classifier.joblib = bare LogisticRegression) and the
    older smoking_crop_final.joblib (dict with a "classifier" key)."""
    jb = next((MODEL_DIR / n for n in ("classifier.joblib", "smoking_crop_final.joblib")
               if (MODEL_DIR / n).exists()), MODEL_DIR / "classifier.joblib")
    npz = jb.with_suffix(".npz")
    if jb.exists() and (not npz.exists() or jb.stat().st_mtime > npz.stat().st_mtime):
        try:
            import joblib  # needs scikit-learn
            clf = joblib.load(jb)
            clf = clf["classifier"] if isinstance(clf, dict) else clf
            coef, b = clf.coef_[0].astype(np.float32), float(clf.intercept_[0])
            np.savez(npz, coef=coef, intercept=np.float32(b))
            return coef, b
        except Exception:
            log.exception("Could not read %s; falling back to %s", jb, npz)
    if npz.exists():
        d = np.load(npz)
        return d["coef"].astype(np.float32), float(d["intercept"])
    return None


class SmokingModel:
    """Process-wide shared YOLO11s + SigLIP + crop classifier. Thread-safe; loads lazily."""

    _instance: Optional["SmokingModel"] = None
    _instance_lock = threading.Lock()

    @classmethod
    def get(cls) -> "SmokingModel":
        from runtime_tuning import MODEL_LOAD_LOCK  # one model load at a time, process-wide

        with MODEL_LOAD_LOCK, cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        import torch
        from ultralytics import YOLO
        from transformers import AutoModel, AutoProcessor

        from runtime_tuning import configure_torch

        configure_torch(torch)
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.det = YOLO(_find_yolo())
        self.sig = AutoModel.from_pretrained(SIGLIP_ID, dtype=self.dtype).to(self.device).eval()
        self.sigp = AutoProcessor.from_pretrained(SIGLIP_ID)
        with torch.inference_mode():
            t = self.sigp(text=POS + NEG, padding="max_length", return_tensors="pt").to(self.device)
            txt = self._as_tensor(self.sig.get_text_features(**t)).float()
            self.txt = txt / txt.norm(dim=-1, keepdim=True)
        self.logit_scale = float(self.sig.logit_scale.exp())
        self.logit_bias = float(self.sig.logit_bias)
        self.sig.text_model = None  # text tower no longer needed: frees ~1.7 GB
        clf = _load_classifier()
        self.coef, self.intercept = clf if clf else (None, 0.0)
        self.has_classifier = clf is not None
        self.detect_threshold = COMBO_DETECT if self.has_classifier else ZS_ONLY_DETECT
        self._lock = threading.Lock()        # this PC: one frame at a time
        self._det_lock = threading.Lock()    # the person detector is not thread-safe
        self._px = self._pixel_setup()
        log.info("Smoking model ready on %s (classifier: %s)", self.device,
                 "yes" if self.has_classifier else "NO - zero-shot only")

    @staticmethod
    def _as_tensor(out):
        return out.pooler_output if hasattr(out, "pooler_output") else out

    def _pixel_setup(self):
        """SigLIP's image processor, done directly: the processor's own resize (torchvision bicubic
        on uint8, on the CPU) and normalisation give the same numbers without its per-call overhead,
        and the GPU worker can resize on CPU threads and normalise on the GPU. (Resizing on the GPU
        differs by up to 16 levels at sharp edges, enough to move a score by 0.07.)
        None: unusual processor settings, use the processor itself."""
        torch = self.torch
        try:
            import torchvision.transforms.v2.functional as tvF
            from transformers.image_processing_backends import TorchvisionBackend

            ip = self.sigp.image_processor
            size = ip.size
            if not (isinstance(ip, TorchvisionBackend) and int(ip.resample) == 3 and ip.do_resize
                    and ip.do_rescale and ip.do_normalize and size.height and size.width
                    and not getattr(ip, "do_center_crop", False) and not getattr(ip, "do_pad", False)):
                return None
            # the processor's fused rescale + normalise: (x - mean / rescale) / (std / rescale)
            mean = torch.tensor(ip.image_mean) * (1.0 / ip.rescale_factor)
            std = torch.tensor(ip.image_std) * (1.0 / ip.rescale_factor)
            return (tvF, [int(size.height), int(size.width)],
                    mean.view(1, -1, 1, 1).to(self.device), std.view(1, -1, 1, 1).to(self.device))
        except Exception:
            log.debug("SigLIP processor fast path unavailable", exc_info=True)
            return None

    def prepare_crops(self, crops_rgb: List[np.ndarray]):
        """Upper-body crops (RGB) -> SigLIP input on the CPU: uint8 [n, 3, 384, 384], resized as the
        processor resizes (the processor's float output if its settings are unusual). Thread-safe."""
        if self._px is None:
            return self.sigp(images=[pad_square(c) for c in crops_rgb], return_tensors="pt")["pixel_values"]
        torch, (tvF, size) = self.torch, self._px[:2]
        return torch.stack([tvF.resize(torch.from_numpy(pad_square(c)).permute(2, 0, 1).contiguous(), size,
                                       interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
                            for c in crops_rgb])

    def _embed(self, x):
        """prepare_crops() output -> (zero_shot[n], image features[n, d])"""
        torch = self.torch
        x = x.to(self.device, non_blocking=True)
        if x.dtype == torch.uint8:
            x = (x.to(torch.float32) - self._px[2]) / self._px[3]
        img = self._as_tensor(self.sig.get_image_features(pixel_values=x.to(self.dtype))).float()
        img = img / img.norm(dim=-1, keepdim=True)
        p = ((img @ self.txt.T) * self.logit_scale + self.logit_bias).softmax(-1)
        return p[:, :len(POS)].sum(-1).cpu().numpy(), img.cpu().numpy()

    def _classify(self, zs: np.ndarray, feats: np.ndarray):
        if not self.has_classifier:
            return zs, None
        # the notebook stores/feeds features as float16 -> float32; do the same for identical scores
        F = feats.astype(np.float16).astype(np.float32)
        return zs, 1.0 / (1.0 + np.exp(-(F @ self.coef + self.intercept)))

    def score_crops(self, crops_rgb: List[np.ndarray], bs: int = 16):
        """-> (zero_shot[n], classifier[n] or None)"""
        with self.torch.inference_mode():
            return self._score_crops(crops_rgb, bs)

    def _score_crops(self, crops_rgb: List[np.ndarray], bs: int):
        zs, feats = [], []
        for i in range(0, len(crops_rgb), bs):
            z, f = self._embed(self.prepare_crops(crops_rgb[i:i + bs]))
            zs.append(z)
            feats.append(f)
        return self._classify(np.concatenate(zs), np.concatenate(feats))

    def score_prepared(self, prepared: list, bs: int = 32):
        """score_crops() for crops prepare_crops() already made (the GPU worker's batches, which
        hold the people of many frames)."""
        torch = self.torch
        x = prepared[0] if len(prepared) == 1 else torch.cat(prepared)
        zs, feats = [], []
        with torch.inference_mode():
            for i in range(0, len(x), bs):
                z, f = self._embed(x[i:i + bs])
                zs.append(z)
                feats.append(f)
        return self._classify(np.concatenate(zs), np.concatenate(feats))

    def _predict(self, frames):
        with self._det_lock:
            return self.det.predict(frames, classes=[0], conf=DET_CONF, imgsz=DET_IMGSZ,
                                    device=0 if self.device == "cuda" else "cpu", verbose=False)

    @staticmethod
    def _boxes(res) -> List[List[float]]:
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        return [[float(v) for v in b] + [float(c)] for b, c in zip(xyxy, conf)]

    def detect(self, frame_bgr: np.ndarray) -> List[List[float]]:
        """People in the frame -> [[x1, y1, x2, y2, conf]] in its own pixels (all sizes)."""
        with self._lock, self.torch.inference_mode():
            return self._boxes(self._predict(frame_bgr)[0])

    def detect_many(self, frames_bgr: List[np.ndarray]) -> List[List[List[float]]]:
        """detect() on several frames in one model call (the GPU worker's batches). Give it frames
        of one size: YOLO pads a batch of mixed sizes to a square, which moves the boxes a little."""
        with self.torch.inference_mode():
            return [self._boxes(r) for r in self._predict(list(frames_bgr))]

    def score_people(self, crops_rgb: List[np.ndarray]):
        """score_crops() for the GPU worker's crop requests (one model call at a time)."""
        with self._lock:
            return self.score_crops(crops_rgb)

    def score_frame(self, frame_bgr: np.ndarray) -> List[Dict]:
        """Every person in the frame -> {box, zs, clf, combo}."""
        torch = self.torch
        with self._lock, torch.inference_mode():
            res = self._predict(frame_bgr)[0]
            boxes = [b for b in res.boxes.xyxy.cpu().numpy() if b[3] - b[1] >= MIN_PERSON_H]
            if not boxes:
                return []
            zs, clf = self.score_crops([upper_body(frame_bgr, b) for b in boxes])
        people = []
        for i, b in enumerate(boxes):
            c = None if clf is None else float(clf[i])
            people.append({"box": [float(v) for v in b], "zs": float(zs[i]), "clf": c,
                           "combo": float(zs[i]) if c is None else (float(zs[i]) + c) / 2})
        return people


_bundle_warned = False


def _remote_threshold(gpu) -> float:
    """SmokingModel.detect_threshold for the worker's copy of the model (it may lack the classifier)."""
    global _bundle_warned
    info = gpu.worker_info("smoke")
    bundle = info.get("bundle")
    if bundle and bundle != MODEL_DIR.name and not _bundle_warned:
        _bundle_warned = True
        log.warning("The GPU server scores smoking with bundle %s but this PC has %s: run "
                    "`python -m gpu_worker.pack` and upload the new zip.", bundle, MODEL_DIR.name)
    return COMBO_DETECT if info.get("classifier", True) else ZS_ONLY_DETECT


def frame_scores(people: List[Dict]):
    """Frame score = most smoking-looking person (0 if nobody)."""
    if not people:
        return 0.0, 0.0
    return max(p["zs"] for p in people), max(p["combo"] for p in people)


def score_clip(path: str, model: Optional[SmokingModel] = None) -> dict:
    """Notebook cell 19 `score_clip`: whole video file -> zero-shot / combined clip scores + decisions."""
    model = model or SmokingModel.get()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 0 < fps < 241 else 25.0
    step, nxt, i, k = fps / SAMPLE_FPS, 0.0, 0, 0
    every = int(EVERY_S * SAMPLE_FPS)
    rows, best = [], None          # rows: (t, n_person, zs, combo) per scored frame
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i >= nxt:
            if k % every == 0:
                people = model.score_frame(f)
                z, c = frame_scores(people)
                t = k / SAMPLE_FPS
                rows.append((t, len(people), z, c))
                if people and (best is None or c > best[0]):
                    best = (c, round(t, 1))
            k += 1
            nxt += step
        i += 1
    cap.release()
    version = MODEL_DIR.name
    if not rows:
        return {"zs": 0.0, "combo": 0.0, "keep_alert": False, "smoking": False, "frames": 0, "peak_t": None,
                "classifier": model.has_classifier, "segments": [], "timeline": [], "model_version": version}

    def rolling(v):
        # == pandas rolling(ROLL, min_periods=1).mean(): the first frames average what is available
        v = np.asarray(v, dtype=float)
        return np.array([v[max(0, j - ROLL + 1):j + 1].mean() for j in range(len(v))])

    times = [r[0] for r in rows]
    zs_s, cb_s = rolling([r[2] for r in rows]), rolling([r[3] for r in rows])
    zs, cb = float(zs_s.max()), float(cb_s.max())
    thr = model.detect_threshold

    # notebook `_segments`: merge consecutive frames whose smoothed combined score >= threshold
    segs = []
    for t, v in zip(times, cb_s):
        if v < thr:
            continue
        if segs and t - segs[-1][1] <= EVERY_S + 1e-6:
            segs[-1] = (segs[-1][0], t, max(segs[-1][2], v))
        else:
            segs.append((t, t, v))
    return {"zs": round(zs, 3), "combo": round(cb, 3),
            "keep_alert": zs >= ZS_FILTER, "smoking": cb >= thr,
            "frames": len(rows), "frames_with_person": sum(1 for r in rows if r[1] > 0),
            "peak_t": best[1] if best else None, "classifier": model.has_classifier,
            "segments": [{"start_s": round(x, 1), "end_s": round(y + EVERY_S, 1), "peak": round(p, 3)}
                         for x, y, p in segs],
            "timeline": [{"t": round(t, 1), "n_person": n, "zero_shot": round(z, 3), "combined": round(c, 3)}
                         for t, n, z, c in rows],
            "model_version": version}


class _Frame:
    """A frame on its way through the GPU server: "full" (one request), or "det" then "crops"."""

    __slots__ = ("t", "frame", "gen", "sent", "req", "stage", "scale", "boxes", "people",
                 "answer_at", "done_at", "ms", "q", "tries")

    def __init__(self, t: float, frame: np.ndarray, gen: int) -> None:
        self.t, self.frame, self.gen = t, frame, gen
        self.sent = time.monotonic()
        self.req = None
        self.stage = ""                 # full | det | crops | done | failed
        self.scale = (1.0, 1.0)
        self.boxes: List[List[float]] = []
        self.people: List[Dict] = []
        self.answer_at: Optional[float] = None
        self.done_at: Optional[float] = None
        self.ms = 0.0
        self.q: Optional[float] = None      # s it waited in the worker's queues (None: not reported)
        self.tries = 0


class CameraSmokingProcessor:
    """Per-camera live smoking detector. Same submit/annotate interface as the other processors."""

    def __init__(self, camera_id: str, on_alert_callback: Optional[Callable[[dict], None]] = None):
        from gpu_worker.dense import Meter

        self.camera_id = camera_id
        self.on_alert_callback = on_alert_callback
        self.source_is_file = False    # set by the camera: a video file may wait for the GPU server
        self.enabled = False
        self.is_running = False
        self.status = "off"            # off | loading | ready | waiting (for the GPU worker) | error
        self.error: Optional[str] = None
        self.threshold = COMBO_DETECT
        self.backend: Optional[str] = None   # where frames are scored: "gpu" (worker) | "cpu"
        self.gpu_ms = 0.0                    # model time on the worker (last_infer_ms adds the network)
        self.checks = Meter()                # frames scored per second
        self.progress = 0                    # frames scored so far (a video file waits on this)
        self._warned_ts = 0.0

        # sampling on this PC: one frame every EVERY_S on the stream's clock
        self._t0 = 0.0
        self._n = 0
        self._next_t: Optional[float] = None
        self._in_queue: queue.Queue = queue.Queue(maxsize=1)
        # per-person scores and the alert rule (smoking_guard/tracking.py)
        self.rule = SmokingRule(COMBO_DETECT, MODEL_DIR)
        self._alerting = False         # someone in the latest frame is a confirmed smoker

        # every frame on the GPU server
        self._dense = False
        self._dlock = threading.Lock()
        self._gen = 0                        # bumped by reset(): answers for older frames are ignored
        self._pending: deque = deque()       # (stream time, frame) not sent yet
        self._inflight: deque = deque()      # _Frame, in the order they were sent
        self._wake = threading.Event()
        self._share = None                   # requests in flight: this camera's share of the GPU server

        self.zs = 0.0
        self.combo = 0.0
        self.last_infer_ms = 0.0
        self.version = 0               # bumped on every state change (drives overlay pushes)
        self._people: List[Dict] = []
        self._people_wh = (1, 1)
        self._people_ts = 0.0
        self._shown_t = -math.inf      # stream time of the frame on screen
        self._last_hit_ts = 0.0
        self._last_alert_t = -math.inf  # stream time of the last alert (cooldown)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

    # ---------- lifecycle ----------
    def start(self):
        if not self.is_running:
            self.is_running = True
            self._stop_event.clear()
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True,
                                                   name=f"smoke-ai-{self.camera_id}")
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
        """Clear scores, boxes and the alert cooldown (video loop/restart or disable): each play of
        a video file is checked as if it were the first."""
        with self._lock:
            self.rule.reset()
            self._alerting = False
            self.zs = self.combo = 0.0
            self._people = []
            self._last_hit_ts = 0.0
            self._last_alert_t = -math.inf
            self._next_t = None
            self._shown_t = -math.inf
        with self._dlock:
            self._gen += 1
            self._pending.clear()
        try:
            self._in_queue.get_nowait()
        except queue.Empty:
            pass
        self.version += 1
        self._wake.set()

    def get_info(self) -> dict:
        return {
            "smoking_enabled": self.enabled,
            "smoking_status": self.status if self.enabled else "off",
            "smoking_error": self.error,
            "smoking_combo": round(self.combo, 3),
            "smoking_zs": round(self.zs, 3),
            "smoking_threshold": self.threshold,
            "smoking_rule": self.rule.describe(),
            "smoking_infer_ms": round(self.last_infer_ms),
            "smoking_backend": self.backend if self.enabled else None,
        }

    def _box_hold_s(self) -> float:
        # keep boxes until the next result (CPU scoring can take several seconds per frame)
        return max(EVERY_S * 2.5, 2.5 * self.last_infer_ms / 1000)

    def people_visible(self) -> bool:
        return bool(self._people) and time.time() - self._people_ts < self._box_hold_s()

    def get_overlay(self) -> Optional[dict]:
        """Compact state + person boxes in normalised coordinates for the web UI."""
        if not self.enabled:
            return None
        with self._lock:
            people = list(self._people) if time.time() - self._people_ts < self._box_hold_s() else []
            rw, rh = self._people_wh
        fx, fy = 1.0 / max(1, rw), 1.0 / max(1, rh)
        return {
            "st": self.status,
            "c": round(self.combo, 3),
            "z": round(self.zs, 3),
            "thr": self.threshold,
            "flag": self.is_flagged(),
            "ms": round(self.last_infer_ms),
            "err": self.error,
            "be": self.backend,
            # c: the person's smoothed score; hit: over the threshold; ok: confirmed (alerting);
            # sm: too small to alert
            "people": [{"b": [round(float(p["box"][0]) * fx, 4), round(float(p["box"][1]) * fy, 4),
                              round(float(p["box"][2]) * fx, 4), round(float(p["box"][3]) * fy, 4)],
                        "c": round(float(p.get("s", p["combo"])), 3),
                        "hit": bool(p.get("hit")), "ok": bool(p.get("confirmed")),
                        "sm": bool(p.get("small"))} for p in people],
        }

    # ---------- camera thread side ----------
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
        """Next sample one EVERY_S later (the notebook's k % 6 at 3 FPS); a gap longer than that
        (a stalled stream, a seek) starts the schedule again."""
        if self._next_t is None or ts < self._t0 or ts - self._next_t > EVERY_S:
            self._t0, self._n = ts, 0
        self._n += 1
        self._next_t = self._t0 + self._n * EVERY_S

    def accepts(self, ts: float) -> bool:
        """Would submit_frame() take this frame? (lets the camera skip work otherwise)"""
        return self.enabled and self.is_running and (self._dense or self._due(ts))

    def submit_frame(self, frame_bgr: np.ndarray, ts: float):
        """Pass the FULL-resolution frame: cigarettes are only a few pixels wide. ts: stream time."""
        if not self.enabled or not self.is_running:
            return
        if self._dense:
            with self._dlock:
                if not self._hold_mode():
                    self._pending.clear()        # live: only the newest frame waits for a slot
                self._pending.append((ts, frame_bgr))
            self._wake.set()
            return
        if not self._due(ts):
            return
        self._take(ts)
        try:
            self._in_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._in_queue.put_nowait((frame_bgr.copy(), ts))
        except queue.Full:
            pass

    def holding(self) -> bool:
        """Should a video file wait before its next frame? (frames are waiting for the GPU server)"""
        return self._dense and self._hold_mode() and len(self._pending) >= HOLD_BACKLOG

    def drained(self) -> bool:
        """Every frame handed over so far has been checked (or there is nothing to wait for)."""
        if not self._dense or not self._hold_mode():
            return True
        return not (self._pending or self._inflight)

    def skip_backlog(self) -> None:
        """The GPU server stopped answering: let the video go on without these frames."""
        with self._dlock:
            self._pending.clear()

    def _flag_hold_s(self) -> float:
        # A new score arrives every max(EVERY_S, inference time) seconds, and CPU scoring can
        # take several seconds per person: hold the flag past that gap or the banner blinks.
        return max(FLAG_HOLD_S, 1.5 * max(EVERY_S, self.last_infer_ms / 1000) + 1.0)

    def is_flagged(self) -> bool:
        """Up while the latest score is over the threshold (until the next score is due), and
        for at least FLAG_HOLD_S after the last hit so a short hit is still seen."""
        if not self.enabled:
            return False
        hold = self._flag_hold_s() if self._alerting else FLAG_HOLD_S
        return time.time() - self._last_hit_ts < hold

    def annotate_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return frame
        out = frame.copy()
        h, w = out.shape[:2]
        scale = max(0.5, min(1.6, w / 1280))
        flagged = self.is_flagged()

        # Person boxes from the last scored frame (kept for a few seconds)
        with self._lock:
            hold = self._box_hold_s()
            people = list(self._people) if time.time() - self._people_ts < hold else []
            rw, rh = self._people_wh
        sx, sy = w / rw, h / rh
        for p in people:
            x1, y1, x2, y2 = p["box"]
            c = p.get("s", p["combo"])
            color = ((0, 0, 255) if p.get("confirmed") else (0, 140, 255) if p.get("hit")
                     else (160, 160, 160) if p.get("small") or c < 0.5 else (0, 200, 255))
            p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
            cv2.rectangle(out, p1, p2, color, max(1, int(2 * scale)))
            text = f"smoke {c:.2f}" + (" (small)" if p.get("small") else "")
            cv2.putText(out, text, (p1[0], max(14, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, color, max(1, int(scale)), cv2.LINE_AA)

        # Status label: top centre, second row (first row is Vandalism AI)
        if flagged:
            text, color, bg = f"SMOKING DETECTED  {self.combo:.2f}", (255, 255, 255), (0, 120, 230)
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 120, 230), max(4, int(6 * scale)))
        elif self.status == "ready":
            text, color, bg = f"Smoking AI  {self.combo:.2f}", (200, 200, 200), (20, 20, 20)
        elif self.status == "loading":
            text, color, bg = "Smoking AI  loading model...", (11, 158, 245), (20, 20, 20)
        elif self.status == "waiting":
            text, color, bg = "Smoking AI  waiting for GPU server...", (11, 158, 245), (20, 20, 20)
        elif self.status == "error":
            text, color, bg = "Smoking AI  ERROR (see logs)", (60, 60, 255), (20, 20, 20)
        else:
            text, color, bg = "Smoking AI", (200, 200, 200), (20, 20, 20)
        fs, ft = 0.65 * scale, max(1, int(round(1.5 * scale)))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        pad = int(8 * scale)
        x, y = (w - tw) // 2, int(84 * scale)
        cv2.rectangle(out, (x - pad, y - th - pad), (x + tw + pad, y + pad), bg, -1)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, ft, cv2.LINE_AA)
        return out

    # ---------- inference thread ----------
    def _set_status(self, status: str, error: Optional[str] = None):
        if status != self.status or error != self.error:
            self.status, self.error = status, error
            self.version += 1

    def _worker_loop(self):
        from gpu_worker.client import gpu

        local: Optional[SmokingModel] = None       # this PC's models: loaded only when they are needed
        local_error: Optional[str] = None
        self._set_status("loading")
        while not self._stop_event.is_set():
            if not self.enabled:
                self._stop_event.wait(0.5)
                continue
            be = gpu.choose("smoke", local_ready=local is not None)
            if be == "cpu" and local is None:
                if local_error is None:
                    self._set_status("loading")
                    try:
                        local = SmokingModel.get()
                    except Exception as e:
                        log.exception("[%s] smoking model failed to load", self.camera_id)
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
                self.threshold = local.detect_threshold if be == "cpu" else _remote_threshold(gpu)
                self._set_status("ready")

            if be == "gpu":
                try:
                    self._run_dense(gpu, local_ready=local is not None)
                except Exception:
                    log.exception("[%s] smoking checks on the GPU server failed", self.camera_id)
                    self._stop_event.wait(1.0)
                continue

            try:
                frame, ts = self._in_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not self.enabled or be is None:
                continue
            t0 = time.time()
            try:
                people = local.score_frame(frame)
                self.gpu_ms = 0.0
            except Exception:
                log.exception("[%s] smoking inference failed", self.camera_id)
                self._stop_event.wait(1.0)
                continue
            self.last_infer_ms = (time.time() - t0) * 1000
            self.checks.add()
            self.progress += 1
            self._apply(frame, people, ts)

    def _apply(self, frame: np.ndarray, people: List[Dict], t: float) -> None:
        """A frame at stream time t was scored: per-person scores and the alert rule."""
        with self._lock:
            if t < self._shown_t:                    # an older frame answered late: ignore it
                return
            self._shown_t = t
            self.rule.threshold = self.threshold
            r = self.rule.update(t, people)
            self._people, self._people_ts = people, time.time()
            self._people_wh = (frame.shape[1], frame.shape[0])
            self.zs, self.combo = r["zs"], r["combo"]
            self._alerting = bool(r["alert"])
        self.version += 1
        if r["alert"]:
            self._on_hit(frame, people, t, r["alert"])

    # ---------- every frame on the GPU server ----------
    def _run_dense(self, gpu, local_ready: bool) -> None:
        """Score frames on the GPU server until it stops being the place to run them."""
        from gpu_worker.client import WorkerUnavailable
        from gpu_worker.dense import share

        with self._dlock:
            self._pending.clear()
            self._dense = True
        with self._lock:
            self._shown_t = -math.inf
        self._share = share("smoke", DENSE_MAX_INFLIGHT)
        self.checks.reset()
        try:
            while not self._stop_event.is_set() and self.enabled:
                if gpu.choose("smoke", local_ready=local_ready) != "gpu":
                    break
                self.threshold = _remote_threshold(gpu)
                self._wake.wait(0.05)
                self._wake.clear()
                if not self._dense_collect(gpu):
                    break
                try:
                    self._dense_send(gpu)
                except WorkerUnavailable:
                    break
        finally:
            with self._dlock:
                self._dense = False
                self._pending.clear()
            for f in self._inflight:
                if f.req is not None:
                    gpu.abandon(f.req)
            self._inflight.clear()
            self._share.leave(self.camera_id)

    def _dense_send(self, gpu) -> None:
        while len(self._inflight) < self._share.allowed(self.camera_id, len(self._inflight)):
            with self._dlock:
                if not self._pending:
                    return
                t, frame = self._pending.popleft()
                gen = self._gen
            f = _Frame(t, frame, gen)
            self._start(gpu, f)
            self._inflight.append(f)

    def _submit(self, gpu, f: _Frame, op: str, blobs: List[bytes]) -> None:
        req = gpu.submit(op, blobs, ttl=REMOTE_TIMEOUT_S)
        f.req, f.answer_at = req, None
        req.future.add_done_callback(lambda _fut, fr=f, req=req: self._answered(fr, req))

    def _answered(self, f: _Frame, req) -> None:
        if f.req is req:                         # not a late answer to an earlier request
            f.answer_at = time.monotonic()
        self._wake.set()

    def _start(self, gpu, f: _Frame) -> None:
        """First request for a frame: the whole frame, or (1080p and up) the detector-size frame."""
        from gpu_worker.protocol import encode_jpeg

        h, w = f.frame.shape[:2]
        dw, dh, r = det_size(w, h)
        if r <= TWO_STEP_MAX_SCALE:
            small = cv2.resize(f.frame, (dw, dh), interpolation=cv2.INTER_LINEAR)
            f.scale = (w / dw, h / dh)
            f.stage = "det"
            self._submit(gpu, f, "smoke_det", [encode_jpeg(small, REMOTE_JPEG_QUALITY)])
        else:
            f.stage = "full"
            self._submit(gpu, f, "smoke", [encode_jpeg(f.frame, REMOTE_JPEG_QUALITY)])

    def _advance(self, gpu, f: _Frame) -> bool:
        """The worker answered f's current request: move it on. False when the connection dropped."""
        from gpu_worker.client import WorkerError, WorkerUnavailable
        from gpu_worker.protocol import encode_jpeg

        try:
            res = gpu.result(f.req)
        except WorkerUnavailable:
            f.stage = "failed"
            return False
        except WorkerError as e:
            f.stage = "failed"
            self._warn_remote(e)
            return True
        f.ms += float(res.get("ms") or 0.0)
        if res.get("q") is not None:
            f.q = (f.q or 0.0) + float(res["q"]) / 1000
        if f.stage == "full":
            f.people = res.get("people") or []
        elif f.stage == "det":
            sx, sy = f.scale
            boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in res.get("boxes") or []]
            f.boxes = [b for b in boxes if b[3] - b[1] >= MIN_PERSON_H]
            if f.boxes:                           # second step: the people, at full resolution
                blobs = [encode_jpeg(cv2.cvtColor(upper_body(f.frame, b), cv2.COLOR_RGB2BGR),
                                     REMOTE_CROP_QUALITY) for b in f.boxes]
                f.stage = "crops"
                try:
                    self._submit(gpu, f, "smoke_crops", blobs)
                except WorkerUnavailable:
                    f.stage = "failed"
                    return False
                return True
            f.people = []
        elif f.stage == "crops":
            zs, clf = res.get("zs") or [], res.get("clf")
            if len(zs) != len(f.boxes):
                f.stage = "failed"
                return True
            f.people = []
            for i, b in enumerate(f.boxes):
                c = None if clf is None else float(clf[i])
                z = float(zs[i])
                f.people.append({"box": b, "zs": z, "clf": c, "combo": z if c is None else (z + c) / 2})
        f.stage = "done"
        f.done_at = f.answer_at or time.monotonic()
        return True

    def _resend(self, gpu, f: _Frame) -> bool:
        """Video files: score a frame the worker failed again, in its place (later frames wait for
        it), so a hiccup on the server does not change the results. False: give up on the frame."""
        if f.gen != self._gen or not self._hold_mode() or f.tries >= MAX_RETRIES:
            return False
        f.tries += 1
        f.boxes, f.people, f.ms, f.q, f.done_at = [], [], 0.0, None, None
        f.sent = time.monotonic()
        self._start(gpu, f)                      # raises WorkerUnavailable
        return True

    def _dense_collect(self, gpu) -> bool:
        """Move frames through their requests; apply finished ones in the order they were sent.
        False when the connection dropped."""
        from gpu_worker.client import WorkerUnavailable

        now = time.monotonic()
        alive = True
        for f in self._inflight:
            if f.stage in ("done", "failed"):
                continue
            if f.answer_at is not None:
                alive = self._advance(gpu, f) and alive
            elif now - f.req.sent > REMOTE_TIMEOUT_S:
                gpu.abandon(f.req)                   # no answer: give up on this frame
                f.stage = "failed"
        while self._inflight and self._inflight[0].stage in ("done", "failed"):
            f = self._inflight[0]
            if f.stage == "failed":                  # again in its place, or give up on it
                if not alive:                        # the connection dropped: the loop restarts
                    break
                self._share.on_failure()
                try:
                    if self._resend(gpu, f):
                        break
                except WorkerUnavailable:
                    return False
                self._inflight.popleft()
                continue
            self._inflight.popleft()
            latency = f.done_at - f.sent
            self._share.on_answer(latency, f.q)
            if f.gen != self._gen:
                continue
            self.last_infer_ms = latency * 1000
            self.gpu_ms = f.ms
            self.checks.add()
            self.progress += 1
            self._on_dense_frame(f)
        return alive

    def _on_dense_frame(self, f: _Frame) -> None:
        self._apply(f.frame, f.people, f.t)

    def _warn_remote(self, e: Exception):
        now = time.time()
        if now - self._warned_ts >= 30:
            self._warned_ts = now
            log.warning("[%s] smoking check on the GPU server failed: %s", self.camera_id, e)

    def _on_hit(self, frame: np.ndarray, people: List[Dict], t: float, alert: List[Dict]):
        """alert: the confirmed smokers. t: the frame's stream time (the alert cooldown runs on it,
        so a video file alerts at the same moments every time it plays).
        Saves the snapshot with boxes (shown in the console), the untouched frame, and each
        smoker's upper-body crop exactly as the model saw it: Real / False alarm in the console
        turns those crops into training data (labeler/feedback.py)."""
        now = time.time()
        self._last_hit_ts = now
        if t - self._last_alert_t < ALERT_COOLDOWN_S:
            return
        self._last_alert_t = t
        snap = raw = None
        crops = []
        top = max(alert, key=lambda p: p.get("s", p["combo"]))
        try:
            out_dir = ROOT_DIR / "output" / "smoking" / self.camera_id
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int(now * 1000) % 1000:03d}"
            img = frame.copy()
            for p in people:
                x1, y1, x2, y2 = (int(v) for v in p["box"])
                color = (0, 0, 255) if p.get("confirmed") else (160, 160, 160)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            path = out_dir / f"{stamp}.jpg"
            cv2.imwrite(str(path), img)
            snap = str(path.relative_to(ROOT_DIR)).replace("\\", "/")
            path = out_dir / f"{stamp}_frame.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            raw = str(path.relative_to(ROOT_DIR)).replace("\\", "/")
            for k, p in enumerate(alert):
                path = out_dir / f"{stamp}_person{k + 1}.jpg"
                crop = cv2.cvtColor(upper_body(frame, p["box"]), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                crops.append({"path": str(path.relative_to(ROOT_DIR)).replace("\\", "/"),
                              "box": [round(float(v), 1) for v in p["box"]],
                              "score": round(float(p.get("s", p["combo"])), 3), "track": p.get("tid")})
        except Exception:
            log.exception("[%s] could not save smoking snapshot", self.camera_id)
        alert_data = {
            "camera_id": self.camera_id,
            "event_id": f"smoke_{self.camera_id}_{int(now * 1000)}",
            "kind": "smoking",
            "severity": "warning",
            "track_id": top.get("tid"),
            "ts": now,
            "time_str": time.strftime("%H:%M:%S", time.localtime(now)),
            "details": {
                "combo": round(float(top.get("s", top["combo"])), 3),
                "zero_shot": round(float(top.get("sz", top["zs"])), 3),
                "threshold": self.threshold,
                "rule": self.rule.describe(),
                "people": len(people),
                "smokers": len(alert),
                "person_px": int(top["box"][3] - top["box"][1]),
                "stream_t": round(float(t), 2),
                "model": MODEL_DIR.name,
                "backend": self.backend,
                "snapshot": snap,
                "frame": raw,
                "crops": crops,
            },
        }
        log.warning("[%s] SMOKING detected (person %s, score %.2f, %s)", self.camera_id, top.get("tid"),
                    alert_data["details"]["combo"], self.rule.describe())
        if self.on_alert_callback:
            try:
                self.on_alert_callback(alert_data)
            except Exception:
                log.exception("[%s] smoking alert callback failed", self.camera_id)
