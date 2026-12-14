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
     Clip / live score = 2-frame rolling mean of the frame scores.

Report's recommended operating points:
  - Standalone detector : combined score  >= 0.75  (74% caught, 76% precision, 5% normal flagged)
  - Alert filter        : zero-shot score >= 0.85  keep the alert, else drop it
                          (keeps 91% of real analytic alerts, removes 51% of false ones)
If the trained classifier file is missing, the detector falls back to zero-shot only at 0.95
(the report's best-F1 zero-shot threshold).
"""
from __future__ import annotations

import os
import time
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
def _default_model_dir() -> Path:
    """Newest versioned bundle (notebook section 7: classifier.joblib + config.json), else the old v1 file."""
    m = ROOT_DIR / "models"
    bundles = sorted(m.glob("smoking_crop_v*/config.json"), key=lambda p: p.parent.name)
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
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        import torch
        from ultralytics import YOLO
        from transformers import AutoModel, AutoProcessor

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
        self._lock = threading.Lock()
        log.info("Smoking model ready on %s (classifier: %s)", self.device,
                 "yes" if self.has_classifier else "NO - zero-shot only")

    @staticmethod
    def _as_tensor(out):
        return out.pooler_output if hasattr(out, "pooler_output") else out

    def score_crops(self, crops_rgb: List[np.ndarray], bs: int = 16):
        """-> (zero_shot[n], classifier[n] or None)"""
        with self.torch.inference_mode():
            return self._score_crops(crops_rgb, bs)

    def _score_crops(self, crops_rgb: List[np.ndarray], bs: int):
        zs, feats = [], []
        for i in range(0, len(crops_rgb), bs):
            px = self.sigp(images=[pad_square(c) for c in crops_rgb[i:i + bs]],
                           return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
            img = self._as_tensor(self.sig.get_image_features(pixel_values=px)).float()
            img = img / img.norm(dim=-1, keepdim=True)
            p = ((img @ self.txt.T) * self.logit_scale + self.logit_bias).softmax(-1)
            zs.append(p[:, :len(POS)].sum(-1).cpu().numpy())
            feats.append(img.cpu().numpy())
        zs = np.concatenate(zs)
        if not self.has_classifier:
            return zs, None
        # the notebook stores/feeds features as float16 -> float32; do the same for identical scores
        F = np.concatenate(feats).astype(np.float16).astype(np.float32)
        clf = 1.0 / (1.0 + np.exp(-(F @ self.coef + self.intercept)))
        return zs, clf

    def score_frame(self, frame_bgr: np.ndarray) -> List[Dict]:
        """Every person in the frame -> {box, zs, clf, combo}."""
        torch = self.torch
        with self._lock, torch.inference_mode():
            res = self.det.predict(frame_bgr, classes=[0], conf=DET_CONF, imgsz=DET_IMGSZ,
                                   device=0 if self.device == "cuda" else "cpu", verbose=False)[0]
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


class CameraSmokingProcessor:
    """Per-camera live smoking detector. Same submit/annotate interface as the other processors."""

    def __init__(self, camera_id: str, on_alert_callback: Optional[Callable[[dict], None]] = None):
        self.camera_id = camera_id
        self.on_alert_callback = on_alert_callback
        self.enabled = False
        self.is_running = False
        self.status = "off"
        self.error: Optional[str] = None
        self.threshold = COMBO_DETECT

        self._in_queue: queue.Queue = queue.Queue(maxsize=1)
        self._last_sample_ts = 0.0
        self._zs_hist: deque = deque(maxlen=ROLL)
        self._cb_hist: deque = deque(maxlen=ROLL)
        self.zs = 0.0
        self.combo = 0.0
        self.last_infer_ms = 0.0
        self._people: List[Dict] = []
        self._people_wh = (1, 1)
        self._people_ts = 0.0
        self._last_hit_ts = 0.0
        self._last_alert_ts = 0.0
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

    def set_enabled(self, enabled: bool):
        self.enabled = enabled
        if enabled:
            self.start()
        else:
            self.reset()

    def reset(self):
        with self._lock:
            self._zs_hist.clear(); self._cb_hist.clear()
            self.zs = self.combo = 0.0
            self._people = []
            self._last_hit_ts = 0.0

    def get_info(self) -> dict:
        return {
            "smoking_enabled": self.enabled,
            "smoking_status": self.status if self.enabled else "off",
            "smoking_error": self.error,
            "smoking_combo": round(self.combo, 3),
            "smoking_zs": round(self.zs, 3),
            "smoking_threshold": self.threshold,
            "smoking_infer_ms": round(self.last_infer_ms),
        }

    # ---------- camera thread side ----------
    def submit_frame(self, frame_bgr: np.ndarray, ts: float):
        """Pass the FULL-resolution frame: cigarettes are only a few pixels wide."""
        if not self.enabled or not self.is_running or ts - self._last_sample_ts < EVERY_S:
            return
        self._last_sample_ts = ts
        try:
            self._in_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._in_queue.put_nowait((frame_bgr.copy(), ts))
        except queue.Full:
            pass

    def is_flagged(self) -> bool:
        return self.enabled and (time.time() - self._last_hit_ts) < FLAG_HOLD_S

    def annotate_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return frame
        out = frame.copy()
        h, w = out.shape[:2]
        scale = max(0.5, min(1.6, w / 1280))
        flagged = self.is_flagged()

        # Person boxes from the last scored frame (kept for a few seconds)
        with self._lock:
            # keep boxes until the next result (CPU scoring can take several seconds per frame)
            hold = max(EVERY_S * 2.5, 2.5 * self.last_infer_ms / 1000)
            people = list(self._people) if time.time() - self._people_ts < hold else []
            rw, rh = self._people_wh
        sx, sy = w / rw, h / rh
        for p in people:
            x1, y1, x2, y2 = p["box"]
            hit = p["combo"] >= self.threshold
            color = (0, 0, 255) if hit else (0, 200, 255) if p["combo"] >= 0.5 else (160, 160, 160)
            p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
            cv2.rectangle(out, p1, p2, color, max(1, int(2 * scale)))
            cv2.putText(out, f"smoke {p['combo']:.2f}", (p1[0], max(14, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, color, max(1, int(scale)), cv2.LINE_AA)

        # Status label: top centre, second row (first row is Vandalism AI)
        if flagged:
            text, color, bg = f"SMOKING DETECTED  {self.combo:.2f}", (255, 255, 255), (0, 120, 230)
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 120, 230), max(4, int(6 * scale)))
        elif self.status == "ready":
            text, color, bg = f"Smoking AI  {self.combo:.2f}", (200, 200, 200), (20, 20, 20)
        elif self.status == "loading":
            text, color, bg = "Smoking AI  loading model...", (11, 158, 245), (20, 20, 20)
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
    def _worker_loop(self):
        self.status = "loading"
        try:
            model = SmokingModel.get()
        except Exception as e:
            self.status, self.error = "error", str(e)
            log.exception("[%s] smoking model failed to load", self.camera_id)
            self.is_running = False
            return
        self.threshold = model.detect_threshold
        self.status, self.error = "ready", None

        while not self._stop_event.is_set():
            try:
                frame, ts = self._in_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not self.enabled:
                continue
            t0 = time.time()
            try:
                people = model.score_frame(frame)
            except Exception:
                log.exception("[%s] smoking inference failed", self.camera_id)
                self._stop_event.wait(1.0)
                continue
            self.last_infer_ms = (time.time() - t0) * 1000
            z, c = frame_scores(people)
            with self._lock:
                self._people, self._people_ts = people, time.time()
                self._people_wh = (frame.shape[1], frame.shape[0])
                self._zs_hist.append(z); self._cb_hist.append(c)
                self.zs = float(np.mean(self._zs_hist))
                self.combo = float(np.mean(self._cb_hist))
            if self.combo >= self.threshold:
                self._on_hit(frame, people)

    def _on_hit(self, frame: np.ndarray, people: List[Dict]):
        now = time.time()
        self._last_hit_ts = now
        if now - self._last_alert_ts < ALERT_COOLDOWN_S:
            return
        self._last_alert_ts = now
        snap = None
        try:
            out_dir = ROOT_DIR / "output" / "smoking" / self.camera_id
            out_dir.mkdir(parents=True, exist_ok=True)
            img = frame.copy()
            for p in people:
                x1, y1, x2, y2 = (int(v) for v in p["box"])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255) if p["combo"] >= self.threshold else (160, 160, 160), 3)
            path = out_dir / time.strftime("%Y%m%d_%H%M%S.jpg", time.localtime(now))
            cv2.imwrite(str(path), img)
            snap = str(path.relative_to(ROOT_DIR))
        except Exception:
            log.exception("[%s] could not save smoking snapshot", self.camera_id)
        alert = {
            "camera_id": self.camera_id,
            "event_id": f"smoke_{self.camera_id}_{int(now * 1000)}",
            "kind": "smoking",
            "severity": "warning",
            "track_id": None,
            "ts": now,
            "time_str": time.strftime("%H:%M:%S", time.localtime(now)),
            "details": {
                "combo": round(self.combo, 3),
                "zero_shot": round(self.zs, 3),
                "threshold": self.threshold,
                "people": len(people),
                "snapshot": snap,
            },
        }
        log.warning("[%s] SMOKING detected (combined=%.2f)", self.camera_id, self.combo)
        if self.on_alert_callback:
            try:
                self.on_alert_callback(alert)
            except Exception:
                log.exception("[%s] smoking alert callback failed", self.camera_id)
