"""
Camera ingestion, encoding and fan-out.

Per camera, every stage runs on its own thread and hands over only the *latest* frame, so a
slow stage drops frames instead of adding delay:

  capture thread   RTSP / video file / test pattern -> decoded frame at native size
                   -> AI processors (cheap submit; each samples at its own rate)
                   AI time is the stream's clock: a video file's own (frame number / fps), so it
                   is checked on the same frames every time it plays. With a GPU server, a video
                   file plays at its own pace and gets as many checks as the server can take, unless
                   Settings › "Videos wait for every check" is on: then it waits for the server when
                   it falls behind, so every frame is checked (live cameras can't wait).
  encoder thread   latest frame -> one JPEG per output width that a browser asked for
                   (never upscaled; nothing is encoded while nobody is watching)
  viewer/live.py   asyncio fan-out of frames + AI overlay data to the browsers

RTSP URLs with a `stream=0|1` parameter (main / sub stream) are switched automatically: the
sub stream while every tile showing the camera is small, the main stream when a tile is
large or when the smoking detector (which needs fine detail) is on.
"""
from __future__ import annotations

import json
import logging
import os
import re
import struct
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from fall_guard.calibration import CubeCalibration
from fall_guard.engine import CameraFallProcessor
from gpu_worker.client import gpu
from gpu_worker.protocol import split_key
from runtime_tuning import boost_current_thread
from smoking_guard.engine import CameraSmokingProcessor
from vandalism_guard.engine import AI_FRAME_WIDTH, CameraVandalismProcessor, ai_resize

from .live import hub, json_default

log = logging.getLogger(__name__)

# Low-latency FFmpeg defaults: RTSP over TCP, no input buffering, 5 s socket timeout.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|tls_verify;0|fflags;nobuffer|flags;low_delay|stimeout;5000000",
)

VIEWER_DIR = Path(__file__).resolve().parent
ROOT_DIR = VIEWER_DIR.parent
CONFIG_FILE = Path(os.getenv("SIGHTWATCH_CONFIG") or (ROOT_DIR / "config" / "cameras.json"))
CONFIG_DIR = CONFIG_FILE.parent

JPEG_QUALITY = int(os.getenv("SW_JPEG_QUALITY", "80"))
AI_HOLD_STALL_S = 20.0       # a video file waiting for the GPU server gives up after this long without progress
NATIVE_SNAP = 0.8            # a requested width >= 80% of the source is served at native size
SUBSTREAM_MAX_WIDTH = 640    # tiles up to this width are served well by a camera's sub stream
VARIANT_UP_DELAY_S = 0.5     # switch to the main stream quickly when a large tile needs it ...
VARIANT_DOWN_DELAY_S = 30.0  # ... and back to the sub stream only after 30 s without need
TEST_PATTERN_SIZE = (1920, 1080)
CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


_CREDENTIALS_RE = re.compile(r'(://[^:/@]+):([^@]+)@')


def mask_url_credentials(url: str) -> str:
    """Masks plaintext passwords in RTSP URLs for API responses and logs."""
    return _CREDENTIALS_RE.sub(r'\1:***@', url)


def restore_masked_url(new_url: str, old_url: Optional[str]) -> str:
    """The UI only ever sees masked URLs: a '***' password means 'keep the stored password'."""
    if not old_url or ":***@" not in new_url:
        return new_url
    m = _CREDENTIALS_RE.search(old_url)
    return new_url.replace(":***@", f":{m.group(2)}@", 1) if m else new_url


# --------------------------------------------------------------------------------------------
# Binary video message (one per encoded frame, shared by every viewer of that output size)
#   u8 type(=1) | u8 id_len | id (utf-8) | u32 seq | u16 w | u16 h | u16 src_w | u16 src_h
#   | f64 capture time (unix s) | JPEG bytes
# --------------------------------------------------------------------------------------------
_PKT = struct.Struct("<IHHHHd")


@dataclass(frozen=True)
class Packet:
    seq: int
    width: int
    height: int
    data: bytes


def build_packet(cam_id: bytes, seq: int, w: int, h: int, src_w: int, src_h: int,
                 ts: float, jpeg) -> bytes:
    return b"".join((bytes((1, len(cam_id))), cam_id,
                     _PKT.pack(seq & 0xFFFFFFFF, w, h, min(src_w, 65535), min(src_h, 65535), ts),
                     jpeg))


def _play_anchor() -> float:
    """The wall clock now, on a 1/1024 s grid: the AI time of a video file's first frame. A frame's
    AI time (anchor + offset) then rounds the same way on every play, so ties between two frames
    (e.g. the nearest one to "5 s before" at 12.5 fps) break the same way each time."""
    return float(int(time.time() * 1024)) / 1024


class CameraState(str, Enum):
    STOPPED = "STOPPED"
    CONNECTING = "CONNECTING"
    LIVE = "LIVE"
    RECONNECTING = "RECONNECTING"


class CameraStream:
    """One camera: capture + encoder threads, AI processors, viewer bookkeeping."""

    def __init__(
        self,
        camera_id: str,
        name: str,
        rtsp_url: str,
        target_width: int = 640,
        reconnect_interval_sec: float = 3.0,
        jpeg_quality: int = JPEG_QUALITY,
        idle_timeout_sec: float = 30.0,
        fall_guard_enabled: bool = False,
        calibration: Optional[dict] = None,
        on_fall_alert: Optional[Callable[[dict], None]] = None,
        vandalism_enabled: bool = False,
        smoking_enabled: bool = False,
    ):
        self.camera_id = camera_id
        self._id_bytes = camera_id.encode("utf-8")[:255]
        self.name = name
        self.rtsp_url = rtsp_url
        self.target_width = target_width          # output width for the classic UI only
        self.reconnect_interval_sec = reconnect_interval_sec
        self.jpeg_quality = jpeg_quality
        self.idle_timeout_sec = idle_timeout_sec
        self.on_fall_alert = on_fall_alert

        self.state = CameraState.STOPPED
        self.fps = 0.0
        self.encode_ms = 0.0
        self.original_resolution: Tuple[int, int] = (0, 0)
        self.scaled_resolution: Tuple[int, int] = (0, 0)
        self.paused = False
        self.variant: Optional[str] = None        # "0" main / "1" sub (URLs with stream=)
        self._variant_pending_since: Optional[float] = None
        self._restart_requested = False
        self._fps_count = 0
        self._fps_t0 = time.time()

        # AI processors (each has its own thread; heavy models are shared process-wide)
        self.fall_guard = CameraFallProcessor(
            camera_id=self.camera_id, target_fps=8.0, on_fall_callback=self._handle_alert)
        if calibration:
            self.set_calibration(calibration)
        if fall_guard_enabled:
            self.fall_guard.set_enabled(True)
        self.vandalism = CameraVandalismProcessor(
            camera_id=self.camera_id, on_alert_callback=self._handle_alert)
        self.smoking = CameraSmokingProcessor(
            camera_id=self.camera_id, on_alert_callback=self._handle_alert)
        # a video file can wait for the GPU server, so that every frame is checked (if switched on)
        self.vandalism.source_is_file = self.smoking.source_is_file = self.is_video_file()
        if vandalism_enabled:
            self.vandalism.set_enabled(True)
        if smoking_enabled:
            self.smoking.set_enabled(True)
        self._ai_wait_ts = 0.0                    # last time the video waited for the GPU server

        # Threads and hand-off state
        self._stop_event = threading.Event()
        self._lock = threading.Lock()             # thread start / idle-exit decisions
        self._cond = threading.Condition()        # capture -> encoder hand-off + profiles
        self._raw: Optional[np.ndarray] = None
        self._raw_seq = 0
        self._raw_ts = 0.0
        self._profiles: Dict[int, int] = {}       # requested width -> live viewers
        self._profiles_ver = 0
        self._packets: Dict[int, Packet] = {}
        self._legacy_subs = 0                     # classic UI viewers (burned-in overlays)
        self._legacy_cond = threading.Condition()
        self._legacy_jpeg: Optional[bytes] = None
        self._legacy_seq = 0
        self.overlay_json: Optional[str] = None
        self._overlay_sig = None
        self._overlay_ts = 0.0
        self._last_demand_ts = time.time()
        self._capture_thread: Optional[threading.Thread] = None
        self._encoder_thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------ AI + settings
    def _handle_alert(self, alert_data: dict):
        alert_data["camera_name"] = self.name
        if self.on_fall_alert:
            self.on_fall_alert(alert_data)

    def set_fall_guard(self, enabled: bool):
        self.fall_guard.set_enabled(enabled)
        self._demand_changed()

    def set_vandalism(self, enabled: bool):
        self.vandalism.set_enabled(enabled)
        self._demand_changed()

    def set_smoking(self, enabled: bool):
        self.smoking.set_enabled(enabled)
        self._demand_changed()

    def set_calibration(self, cal_data: Optional[dict]):
        cfg = CubeCalibration.from_dict(cal_data) if cal_data else None
        self.fall_guard.set_calibration(cfg)

    def _annotate(self, frame: np.ndarray) -> np.ndarray:
        """Burn AI overlays into a frame (classic UI only; the new UI draws them itself)."""
        out = self.vandalism.annotate_frame(self.fall_guard.annotate_frame(frame))
        return self.smoking.annotate_frame(out)

    def _reset_ai_state(self):
        self.fall_guard.detector.states.clear()
        with self.fall_guard._annot_lock:
            self.fall_guard._latest_annotations = None
        self.fall_guard.version += 1
        self.vandalism.reset()
        self.smoking.reset()

    def _submit_ai(self, frame: np.ndarray, ts: float):
        """ts: the frame's stream time (a video file's own clock, a live camera's arrival time)."""
        fg, vd, sm = self.fall_guard, self.vandalism, self.smoking
        small = None
        if fg.accepts():
            small = self._ai_frame(frame)
            fg.submit_frame(small, ts)     # each processor re-checks its own sampling rate
        if vd.accepts(ts):
            # every frame with a GPU server: the vandalism engine shrinks those on its own thread
            vd.submit_frame(frame, ts, small)
        if sm.accepts(ts):
            sm.submit_frame(frame, ts)     # full resolution: cigarettes are a few pixels wide

    @staticmethod
    def _ai_frame(frame: np.ndarray) -> np.ndarray:
        return ai_resize(frame)

    def _hold_for_ai(self):
        """A video file whose frames are all checked on the GPU server waits here while frames are
        queued for it, so none is skipped. Gives up after AI_HOLD_STALL_S without progress."""
        vd, sm = self.vandalism, self.smoking
        if not (vd.holding() or sm.holding()):
            return
        self._ai_wait_ts = time.time()
        progress, last = vd.progress + sm.progress, time.monotonic()
        while not self._stop_event.is_set() and not self._restart_requested and not self.paused:
            self._stop_event.wait(0.005)
            if not (vd.holding() or sm.holding()):
                return
            self._ai_wait_ts = time.time()
            now_progress = vd.progress + sm.progress
            if now_progress != progress:
                progress, last = now_progress, time.monotonic()
            elif time.monotonic() - last > AI_HOLD_STALL_S:
                log.warning("[%s] the GPU server checked nothing for %.0f s: playing on without "
                            "the waiting frames", self.camera_id, AI_HOLD_STALL_S)
                vd.skip_backlog()
                sm.skip_backlog()
                return

    def _drain_ai(self):
        """Before a video file loops: let the GPU server finish this play's frames, so every play
        is checked on the same frames."""
        vd, sm = self.vandalism, self.smoking
        progress, last = vd.progress + sm.progress, time.monotonic()
        while not (vd.drained() and sm.drained()):
            if self._stop_event.is_set() or self._restart_requested or self.paused:
                return
            self._stop_event.wait(0.01)
            now_progress = vd.progress + sm.progress
            if now_progress != progress:
                progress, last = now_progress, time.monotonic()
            elif time.monotonic() - last > AI_HOLD_STALL_S:
                return

    # ------------------------------------------------------------------ source helpers
    def is_video_file(self) -> bool:
        u = self.rtsp_url.strip()
        if u.startswith(("video:", "file:")):
            return True
        return not u.startswith(("rtsp://", "rtsps://", "http://", "https://", "test:"))

    def source_type(self) -> str:
        if self.rtsp_url.startswith("test:"):
            return "test"
        return "file" if self.is_video_file() else "rtsp"

    def _resolve_video_path(self) -> str:
        u = self.rtsp_url.strip()
        if u.startswith("video:"):
            u = u[6:]
        elif u.startswith("file://"):
            u = u[7:]
        elif u.startswith("file:"):
            u = u[5:]
        p = Path(u)
        if not p.is_absolute():
            candidate = ROOT_DIR / p
            if candidate.exists():
                return str(candidate)
        return str(p)

    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    def restart_video(self):
        self._restart_requested = True
        self.paused = False

    def _has_variants(self) -> bool:
        return re.search(r"[?&]stream=[01]\b", self.rtsp_url) is not None

    def _demand_width(self) -> int:
        widths = list(self._profiles)
        if self._legacy_subs > 0:
            widths.append(self.target_width)
        return max(widths, default=0)

    def _wanted_variant(self) -> Optional[str]:
        if not self._has_variants():
            return None
        high = self.smoking.enabled or self._demand_width() > SUBSTREAM_MAX_WIDTH
        return "0" if high else "1"

    def _variant_switch_due(self) -> bool:
        want = self._wanted_variant()
        if want is None or want == self.variant:
            self._variant_pending_since = None
            return False
        now = time.time()
        if self._variant_pending_since is None:
            self._variant_pending_since = now
        delay = VARIANT_UP_DELAY_S if want == "0" else VARIANT_DOWN_DELAY_S
        return now - self._variant_pending_since >= delay

    def get_effective_url(self, variant: Optional[str] = None) -> str:
        if variant is None or not self._has_variants():
            return self.rtsp_url
        return re.sub(r"stream=[01]\b", f"stream={variant}", self.rtsp_url)

    def set_target_width(self, width: int):
        self.target_width = max(160, min(3840, int(width)))

    # ------------------------------------------------------------------ viewers
    def add_profile(self, width: int):
        """A browser tile wants this camera at (up to) `width` pixels."""
        with self._cond:
            self._profiles[width] = self._profiles.get(width, 0) + 1
            self._profiles_ver += 1
            self._overlay_sig = None       # push the current overlay to the new viewer
            self._cond.notify_all()
        self._last_demand_ts = time.time()
        self.start()

    def remove_profile(self, width: int):
        with self._cond:
            n = self._profiles.get(width, 0) - 1
            if n > 0:
                self._profiles[width] = n
            else:
                self._profiles.pop(width, None)
                self._packets.pop(width, None)
            self._profiles_ver += 1
        self._last_demand_ts = time.time()

    def latest_packet(self, width: int) -> Optional[Packet]:
        return self._packets.get(width)

    def adopt_viewers(self, old: "CameraStream"):
        """Keep live viewers attached when a camera is re-created (edit = new CameraStream)."""
        with old._cond:
            profiles, legacy = dict(old._profiles), old._legacy_subs
        with self._cond:
            for w, n in profiles.items():
                self._profiles[w] = self._profiles.get(w, 0) + n
            self._legacy_subs += legacy
            self._profiles_ver += 1

    def viewer_count(self) -> int:
        return sum(self._profiles.values()) + self._legacy_subs

    def subscribe(self):
        """Classic UI viewer (MJPEG / per-camera WebSocket with burned-in overlays)."""
        with self._cond:
            self._legacy_subs += 1
            self._profiles_ver += 1
            self._cond.notify_all()
        self._last_demand_ts = time.time()
        self.start()

    def unsubscribe(self):
        with self._cond:
            self._legacy_subs = max(0, self._legacy_subs - 1)
        self._last_demand_ts = time.time()

    def _needed(self) -> bool:
        return (self._legacy_subs > 0 or bool(self._profiles) or self.fall_guard.enabled
                or self.vandalism.enabled or self.smoking.enabled)

    def _demand_changed(self):
        self._last_demand_ts = time.time()
        if self._needed():
            self.start()
        with self._cond:
            self._cond.notify_all()

    def _idle_due(self) -> bool:
        """True when nobody (viewer or AI) has needed this camera for idle_timeout_sec."""
        if self._needed():
            self._last_demand_ts = time.time()
            return False
        return time.time() - self._last_demand_ts >= self.idle_timeout_sec

    def _idle_exit(self) -> bool:
        """Capture-thread check: True when the thread should exit because the camera is idle."""
        if not self._idle_due():
            return False
        with self._lock:
            if self._needed():
                return False
            self._capture_thread = None    # a later start() spawns a fresh capture thread
            return True

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        if self._stop_event.is_set():
            return
        with self._lock:
            if self._encoder_thread is None or not self._encoder_thread.is_alive():
                self._encoder_thread = threading.Thread(
                    target=self._encoder_loop, daemon=True, name=f"cam-enc-{self.camera_id}")
                self._encoder_thread.start()
            if self._capture_thread is None or not self._capture_thread.is_alive():
                self._capture_thread = threading.Thread(
                    target=self._capture_main, daemon=True, name=f"cam-cap-{self.camera_id}")
                self._capture_thread.start()

    def stop(self):
        # The capture thread releases its own VideoCapture when it sees the stop event:
        # releasing it from here while read() runs in that thread can crash inside FFmpeg.
        self._stop_event.set()
        self.fall_guard.stop()
        self.vandalism.stop()
        self.smoking.stop()
        with self._cond:
            self._cond.notify_all()
        with self._legacy_cond:
            self._legacy_cond.notify_all()
        for t in (self._capture_thread, self._encoder_thread):
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=0.1)
        self.state = CameraState.STOPPED

    # ------------------------------------------------------------------ info
    def get_info(self) -> dict:
        return {
            "id": self.camera_id,
            "name": self.name,
            "url": mask_url_credentials(self.rtsp_url),
            "source": self.source_type(),
            "state": self.state.value,
            "is_connected": (self.state == CameraState.LIVE),
            "fps": round(self.fps, 1),
            "original_resolution": (
                f"{self.original_resolution[0]}x{self.original_resolution[1]}"
                if self.original_resolution[0] > 0 else "N/A"
            ),
            "scaled_resolution": (
                f"{self.scaled_resolution[0]}x{self.scaled_resolution[1]}"
                if self.scaled_resolution[0] > 0 else "N/A"
            ),
            "target_width": self.target_width,
            "subscribers": self.viewer_count(),
            "variant": self.variant,
            "fall_guard_enabled": self.fall_guard.enabled,
            "fall_guard_status": self.fall_guard.status if self.fall_guard.enabled else "off",
            "calibration": self.fall_guard.get_calibration_dict(),
            "is_video_file": self.is_video_file(),
            "paused": self.paused,
            **self.vandalism.get_info(),
            **self.smoking.get_info(),
        }

    def get_stats(self) -> dict:
        """Compact 1 Hz status for the web UI."""
        fg, vd, sm = self.fall_guard, self.vandalism, self.smoking
        return {
            "st": self.state.value,
            "fps": round(self.fps, 1),
            "res": list(self.original_resolution),
            "var": self.variant,
            "enc": round(self.encode_ms, 1),
            "paused": self.paused,
            "viewers": self.viewer_count(),
            "ai": {
                "fall": {"on": fg.enabled, "st": fg.status if fg.enabled else "off",
                         "ms": round(fg.last_infer_ms)},
                # chk: checks per second (vandalism: clips, one ending at each checked frame)
                "vandal": {"on": vd.enabled, "st": vd.status if vd.enabled else "off",
                           "p": round(vd.smoothed, 3), "thr": vd.threshold, "flag": vd.is_flagged(),
                           "ms": round(vd.last_infer_ms), "err": vd.error,
                           "be": vd.backend, "gms": round(vd.gpu_ms),
                           "chk": round(vd.checks.rate(), 1) if vd.enabled else 0},
                "smoke": {"on": sm.enabled, "st": sm.status if sm.enabled else "off",
                          "c": round(sm.combo, 3), "z": round(sm.zs, 3), "thr": sm.threshold,
                          "flag": sm.is_flagged(), "ms": round(sm.last_infer_ms), "err": sm.error,
                          "be": sm.backend, "gms": round(sm.gpu_ms),
                          "chk": round(sm.checks.rate(), 1) if sm.enabled else 0},
            },
            # the video is waiting for the GPU server to check every frame (it plays slower)
            "ai_wait": time.time() - self._ai_wait_ts < 2.0,
        }

    # ------------------------------------------------------------------ classic UI frames
    def get_latest_jpeg(self) -> bytes:
        with self._legacy_cond:
            if self._legacy_jpeg is not None:
                return self._legacy_jpeg
        return self._generate_placeholder_jpeg("Connecting...")

    def legacy_frame(self) -> Tuple[Optional[bytes], int]:
        return self._legacy_jpeg, self._legacy_seq

    def get_latest_raw(self) -> Optional[np.ndarray]:
        frame = self._raw
        return None if frame is None else frame.copy()

    def wait_for_next_frame(self, last_seq: int, timeout: float = 1.0) -> Tuple[Optional[bytes], int]:
        with self._legacy_cond:
            if self._legacy_seq == last_seq and not self._stop_event.is_set():
                self._legacy_cond.wait(timeout=timeout)
            return self._legacy_jpeg, self._legacy_seq

    def generate_mjpeg_stream(self) -> Generator[bytes, None, None]:
        self.subscribe()
        last_seq = -1
        try:
            while not self._stop_event.is_set():
                frame_bytes, seq = self.wait_for_next_frame(last_seq, timeout=0.5)
                if frame_bytes is None:
                    frame_bytes = self._generate_placeholder_jpeg("Connecting...")
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        finally:
            self.unsubscribe()

    def _set_legacy_jpeg(self, jpeg: bytes):
        with self._legacy_cond:
            self._legacy_jpeg = jpeg
            self._legacy_seq += 1
            self._legacy_cond.notify_all()
        hub.notify(self.camera_id, "legacy")

    def _legacy_placeholder(self, status: str):
        if self._legacy_subs > 0:
            self._set_legacy_jpeg(self._generate_placeholder_jpeg(status))

    def _generate_placeholder_jpeg(self, status: str) -> bytes:
        w = min(self.target_width, 1280) if self.target_width > 0 else 640
        h = max(180, int(w * (9 / 16)))
        img = np.full((h, w, 3), (20, 22, 28), dtype=np.uint8)
        cv2.rectangle(img, (2, 2), (w - 3, h - 3), (50, 54, 65), 1)
        cv2.putText(img, self.name, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA)
        cv2.putText(img, status, (18, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 158, 11), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return buf.tobytes() if ok else b""

    # ------------------------------------------------------------------ encoder thread
    def _encoder_loop(self):
        boost_current_thread()
        params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        last_seq, last_pver = -1, -1
        while not self._stop_event.is_set():
            with self._cond:
                if self._raw_seq == last_seq and self._profiles_ver == last_pver:
                    self._cond.wait(timeout=0.5)
                if self._stop_event.is_set():
                    break
                frame, seq, ts = self._raw, self._raw_seq, self._raw_ts
                profiles = tuple(self._profiles)
                pver = self._profiles_ver
                legacy = self._legacy_subs > 0
            changed = seq != last_seq or pver != last_pver
            last_seq, last_pver = seq, pver
            try:
                if frame is not None and changed:
                    if profiles:
                        self._encode_profiles(frame, seq, ts, profiles, params)
                    if legacy:
                        self._encode_legacy(frame, params)
                elif frame is not None and legacy and self.paused:
                    self._encode_legacy(frame, params)   # keep burned-in overlays fresh while paused
                if profiles:
                    self._publish_overlay()
            except Exception:
                log.exception("[%s] encoder error", self.camera_id)
                self._stop_event.wait(0.2)

    def _encode_profiles(self, frame: np.ndarray, seq: int, ts: float, profiles, params):
        h, w = frame.shape[:2]
        by_width: Dict[int, Packet] = {}
        assigned: Dict[int, Packet] = {}
        t0 = time.perf_counter()
        for p in sorted(profiles, reverse=True):
            ow = w if p >= w * NATIVE_SNAP else p
            pkt = by_width.get(ow)
            if pkt is None:
                if ow == w:
                    img = frame
                else:
                    interp = cv2.INTER_AREA if ow * 2 <= w else cv2.INTER_LINEAR
                    img = cv2.resize(frame, (ow, max(2, round(h * ow / w))), interpolation=interp)
                ok, buf = cv2.imencode(".jpg", img, params)
                if not ok:
                    continue
                ih, iw = img.shape[:2]
                pkt = Packet(seq, iw, ih, build_packet(self._id_bytes, seq, iw, ih, w, h, ts, buf.data))
                by_width[ow] = pkt
            assigned[p] = pkt
        if by_width:
            dt = (time.perf_counter() - t0) * 1000 / len(by_width)
            self.encode_ms = dt if self.encode_ms == 0 else 0.9 * self.encode_ms + 0.1 * dt
        with self._cond:
            for p, pkt in assigned.items():
                if p in self._profiles:
                    self._packets[p] = pkt
        hub.notify(self.camera_id, "frame")

    def _encode_legacy(self, frame: np.ndarray, params):
        h, w = frame.shape[:2]
        tw = min(self.target_width or w, w)          # never upscale
        img = frame if tw >= w else cv2.resize(
            frame, (tw, max(2, round(h * tw / w))), interpolation=cv2.INTER_AREA)
        self.scaled_resolution = (img.shape[1], img.shape[0])
        img = self._annotate(img)
        ok, buf = cv2.imencode(".jpg", img, params)
        if ok:
            self._set_legacy_jpeg(buf.tobytes())

    def _publish_overlay(self):
        fg, vd, sm = self.fall_guard, self.vandalism, self.smoking
        sig = (fg.version, vd.version, sm.version, vd.is_flagged(), sm.is_flagged(), sm.people_visible())
        now = time.monotonic()
        if sig == self._overlay_sig and now - self._overlay_ts < 5.0:
            return
        self._overlay_sig, self._overlay_ts = sig, now
        self.overlay_json = json.dumps({
            "t": "ov",
            "cam": self.camera_id,
            "fall": fg.get_overlay(),
            "vandal": vd.get_overlay(),
            "smoke": sm.get_overlay(),
        }, separators=(",", ":"), default=json_default)
        hub.notify(self.camera_id, "overlay")

    # ------------------------------------------------------------------ capture thread
    def _handle_frame(self, frame: np.ndarray, ts: float, t_ai: Optional[float] = None):
        """ts: when the frame was captured (wall clock, for the viewers). t_ai: its stream time for
        the AI, when that is not ts (a video file's own clock)."""
        h, w = frame.shape[:2]
        if self.original_resolution != (w, h):
            self.original_resolution = (w, h)
        self._fps_count += 1
        if ts - self._fps_t0 >= 1.0:
            self.fps = self._fps_count / (ts - self._fps_t0)
            self._fps_count, self._fps_t0 = 0, ts
        with self._cond:
            self._raw, self._raw_ts = frame, ts
            self._raw_seq += 1
            self._cond.notify_all()
        self._submit_ai(frame, ts if t_ai is None else t_ai)

    def _reset_fps(self):
        self._fps_count, self._fps_t0 = 0, time.time()

    def _capture_main(self):
        boost_current_thread()
        try:
            if self.rtsp_url.startswith("test:"):
                self._run_test_pattern()
            elif self.is_video_file():
                self._run_video_file()
            else:
                self._run_rtsp()
        except Exception:
            log.exception("[%s] capture thread crashed", self.camera_id)
        finally:
            # Only touch shared state if no newer capture thread has taken over.
            if self._capture_thread in (None, threading.current_thread()):
                self.fps = 0.0
                if self._stop_event.is_set() or self.state == CameraState.LIVE:
                    self.state = CameraState.STOPPED

    @staticmethod
    def _release(cap: Optional[cv2.VideoCapture]):
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _run_rtsp(self):
        while not self._stop_event.is_set():
            if self._idle_exit():
                self.state = CameraState.STOPPED
                return
            if self.state != CameraState.RECONNECTING:
                self.state = CameraState.CONNECTING
            self.variant = self._wanted_variant()
            self._variant_pending_since = None
            cap = cv2.VideoCapture(self.get_effective_url(self.variant), cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap = cap
            if not cap.isOpened():
                self._release(cap)
                self._cap = None
                self.state = CameraState.RECONNECTING
                self._legacy_placeholder("Connection Failed")
                self._stop_event.wait(self.reconnect_interval_sec)
                continue

            self.state = CameraState.LIVE
            self._reset_fps()
            switching = idle = False
            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    self._handle_frame(frame, time.time())
                    if self._variant_switch_due():
                        switching = True
                        log.info("[%s] switching to %s stream", self.camera_id,
                                 "main" if self._wanted_variant() == "0" else "sub")
                        break
                    if self._idle_exit():
                        idle = True
                        break
            finally:
                self._release(cap)
                if self._cap is cap:
                    self._cap = None
            if idle:
                self.state = CameraState.STOPPED
                return
            self.fps = 0.0
            if self._stop_event.is_set():
                break
            if not switching:
                self.state = CameraState.RECONNECTING
                self._legacy_placeholder("Disconnected (Retrying)")
                self._stop_event.wait(self.reconnect_interval_sec)

    def _open_file(self, path: str) -> Optional[cv2.VideoCapture]:
        if os.name == "nt":  # MSMF for local files: never contends with FFmpeg RTSP open locks
            cap = cv2.VideoCapture(path, cv2.CAP_MSMF)
            if cap.isOpened():
                return cap
            cap.release()
        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            return cap
        cap.release()
        return None

    @staticmethod
    def _pace(next_t: float) -> float:
        """Sleep until next_t (perf_counter); returns the schedule to use for the next frame."""
        delay = next_t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)          # high-resolution timer on Windows (Python >= 3.11)
            return next_t
        return time.perf_counter() if delay < -0.5 else next_t  # fell far behind: don't fast-forward

    def _run_video_file(self):
        """Plays a local video file at its real frame rate, looping, with pause / restart.

        Media Foundation cannot seek once a read has hit the end of the file (set() succeeds but
        every later read fails), so the loop rewinds just before the last frame. If the frame count
        was wrong and the end is hit anyway, the file is reopened in place and the readable length
        is remembered for the next loop."""
        readable: Dict[str, int] = {}   # path -> frames that could actually be read
        looping = False                 # reopening only to loop back: keep the tile LIVE
        next_t = time.perf_counter()
        anchor = _play_anchor()         # AI time of frame 0 in this play: wall clock when it starts
        while not self._stop_event.is_set():
            if not looping and self.state != CameraState.RECONNECTING:
                self.state = CameraState.CONNECTING
            path = self._resolve_video_path()
            if not Path(path).exists():
                self.state = CameraState.RECONNECTING
                self._legacy_placeholder(f"File not found: {Path(path).name}")
                self._stop_event.wait(2.0)
                continue
            cap = self._open_file(path)
            if cap is None:
                self.state = CameraState.RECONNECTING
                self._stop_event.wait(2.0)
                continue
            self._cap = cap
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            interval = 1.0 / (src_fps if 5.0 <= src_fps <= 60.0 else 25.0)
            n_frames = readable.get(path) or int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            pos = 0
            if not looping:
                self.state = CameraState.LIVE
                self._reset_fps()
                next_t = time.perf_counter()
            looping = False
            try:
                while not self._stop_event.is_set():
                    if self._idle_due():
                        # Nobody watching: hold the file open at its position (seeking a long
                        # file on resume can take seconds) and wait for demand without using CPU.
                        self.state = CameraState.STOPPED
                        self.fps = 0.0
                        while not self._stop_event.is_set() and not self._needed():
                            self._stop_event.wait(0.25)
                        self._last_demand_ts = time.time()
                        self.state = CameraState.LIVE
                        self._reset_fps()
                        next_t = time.perf_counter()
                        continue
                    restart = self._restart_requested
                    if restart or (n_frames > 2 and pos >= n_frames - 2):
                        if not restart:
                            self._drain_ai()           # finish checking this play first
                        self._restart_requested = False
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        pos = 0
                        self._reset_ai_state()
                        if restart:
                            next_t = time.perf_counter()
                    if self.paused:
                        self.fps = 0.0
                        self._stop_event.wait(0.05)
                        next_t = time.perf_counter()
                        continue
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if pos:
                            readable[path] = pos       # true length: rewind before it next time
                        looping = pos > 0              # played some frames: loop by reopening
                        break
                    if pos == 0:
                        anchor = _play_anchor()
                    pos += 1
                    # AI time runs on the file's clock: the same frames are sampled on every play,
                    # and the models see the true pace even when the video waits for the GPU
                    self._handle_frame(frame, time.time(), anchor + (pos - 1) * interval)
                    self._hold_for_ai()
                    next_t = self._pace(next_t + interval)
            finally:
                self._release(cap)
                if self._cap is cap:
                    self._cap = None
            if looping:
                self._drain_ai()
                self._reset_ai_state()
                continue
            self.fps = 0.0
            if not self._stop_event.is_set():      # opened, but not even the first frame decoded
                self.state = CameraState.RECONNECTING
                self._legacy_placeholder(f"Cannot read video: {Path(path).name}")
                self._stop_event.wait(2.0)

    def _run_test_pattern(self):
        """Synthetic moving test feed (no camera needed)."""
        self.state = CameraState.LIVE
        w, h = TEST_PATTERN_SIZE
        base = np.full((h, w, 3), (30, 24, 22), dtype=np.uint8)
        for x in range(0, w, 120):
            cv2.line(base, (x, 0), (x, h), (44, 38, 36), 1)
        for y in range(0, h, 120):
            cv2.line(base, (0, y), (w, y), (44, 38, 36), 1)
        cv2.putText(base, f"TEST PATTERN  {self.name}", (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.2,
                    (240, 240, 240), 4, cv2.LINE_AA)
        cv2.putText(base, f"{w}x{h} @ 25 fps", (80, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    (129, 185, 16), 3, cv2.LINE_AA)
        pos_x, interval = 60, 1.0 / 25.0
        self._reset_fps()
        next_t = time.perf_counter()
        while not self._stop_event.is_set():
            if self._idle_exit():
                self.state = CameraState.STOPPED
                return
            if self.paused:
                self._stop_event.wait(0.05)
                next_t = time.perf_counter()
                continue
            frame = base.copy()
            pos_x = (pos_x + 12) % (w - 360)
            cv2.rectangle(frame, (pos_x, 420), (pos_x + 300, 720), (235, 99, 37), -1)
            cv2.circle(frame, (pos_x + 150, 570), 50, (255, 255, 255), -1)
            cv2.putText(frame, time.strftime("%H:%M:%S"), (80, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                        (200, 200, 200), 3, cv2.LINE_AA)
            self.state = CameraState.LIVE
            self._handle_frame(frame, time.time())
            next_t = self._pace(next_t + interval)


class CameraFleetManager:
    """Coordinates the camera streams, alert history and JSON persistence."""

    def __init__(self, default_target_width: int = 640):
        self.default_target_width = default_target_width
        self.cameras: Dict[str, CameraStream] = {}
        self.grid_settings = {
            "grid_n": 2,
            "target_width": default_target_width,
            "fall_guard_global": False,
        }
        self.fall_alerts_history: List[dict] = []
        self._alert_listeners: List[Callable[[dict], None]] = []
        self._change_listeners: List[Callable[[], None]] = []
        self._lock = threading.RLock()
        self._gpu_saved = False        # GPU worker settings belong in the config file
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        self.load_config()

    # ---- listeners ----
    def add_alert_listener(self, cb: Callable[[dict], None]):
        with self._lock:
            if cb not in self._alert_listeners:
                self._alert_listeners.append(cb)

    def add_change_listener(self, cb: Callable[[], None]):
        with self._lock:
            if cb not in self._change_listeners:
                self._change_listeners.append(cb)

    def _changed(self):
        for cb in list(self._change_listeners):
            try:
                cb()
            except Exception:
                log.exception("change listener failed")

    def on_camera_fall_alert(self, alert_data: dict):
        with self._lock:
            self.fall_alerts_history.append(alert_data)
            if len(self.fall_alerts_history) > 200:
                del self.fall_alerts_history[:-200]
            listeners = list(self._alert_listeners)
        for cb in listeners:
            try:
                cb(alert_data)
            except Exception:
                log.exception("alert listener failed")

    def clear_alerts(self):
        with self._lock:
            self.fall_alerts_history.clear()

    # ---- persistence ----
    def load_config(self):
        if CONFIG_FILE.exists():
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.grid_settings = {**self.grid_settings, **data.get("settings", {})}
                self._configure_gpu(data.get("gpu_worker"))   # before the cameras start their AI
                for item in data.get("cameras", []):
                    cam = CameraStream(
                        camera_id=item["id"],
                        name=item["name"],
                        rtsp_url=item["url"],
                        target_width=item.get("target_width", self.grid_settings["target_width"]),
                        fall_guard_enabled=item.get("fall_guard_enabled", self.grid_settings.get("fall_guard_global", False)),
                        calibration=item.get("calibration"),
                        on_fall_alert=self.on_camera_fall_alert,
                        vandalism_enabled=item.get("vandalism_enabled", False),
                        smoking_enabled=item.get("smoking_enabled", False),
                    )
                    self.cameras[item["id"]] = cam
                    cam.start()
                return
            except Exception as e:
                print(f"[!] Warning: Failed to parse {CONFIG_FILE}: {e}")
        self._init_from_env()

    def _configure_gpu(self, saved: Optional[dict]):
        """GPU worker settings: the config file (Settings panel) first, else SW_GPU_WORKER_URL and
        SW_GPU_WORKER_TOKEN from the environment."""
        saved = saved if isinstance(saved, dict) else {}
        self._gpu_saved = bool(saved)
        url, key = split_key(saved.get("url") or os.getenv("SW_GPU_WORKER_URL", ""))
        token = key or saved.get("token") or os.getenv("SW_GPU_WORKER_TOKEN", "")
        gpu.configure(url=url, token=token, enabled=bool(saved.get("enabled", url and token)),
                      fallback=bool(saved.get("fallback", True)),
                      # (configs from before 18 Dec 2026 have "files_every_frame", on by default:
                      # ignored, so that videos play smoothly unless switched on again)
                      files_wait=bool(saved.get("files_wait", False)))

    def set_gpu_worker(self, url: Optional[str] = None, token: Optional[str] = None,
                       enabled: Optional[bool] = None, fallback: Optional[bool] = None,
                       files_wait: Optional[bool] = None):
        """Settings panel. A cleared URL keeps the switch and the saved key: vandalism and smoking
        run on this PC until a URL is pasted again."""
        gpu.configure(url=url, token=token, enabled=enabled, fallback=fallback,
                      files_wait=files_wait)
        self._gpu_saved = True
        self.save_config()

    def _init_from_env(self):
        if not self._gpu_saved:
            self._configure_gpu(None)
        env_urls_str = os.getenv("RTSP_URLS", "")
        urls = [u.strip().strip('"').strip("'") for u in env_urls_str.split(",") if u.strip()]
        if not urls:
            urls = ["test:1", "test:2", "test:3", "test:4"]
        for i, url in enumerate(urls):
            cam_id = f"cam_{i+1}"
            cam = CameraStream(
                camera_id=cam_id,
                name=f"Camera {i+1}",
                rtsp_url=url,
                target_width=self.grid_settings["target_width"],
                fall_guard_enabled=self.grid_settings.get("fall_guard_global", False),
                on_fall_alert=self.on_camera_fall_alert,
            )
            self.cameras[cam_id] = cam
            cam.start()
        self.save_config()

    def save_config(self):
        with self._lock:
            data = {
                "settings": self.grid_settings,
                "cameras": [
                    {
                        "id": cam.camera_id,
                        "name": cam.name,
                        "url": cam.rtsp_url,
                        "target_width": cam.target_width,
                        "fall_guard_enabled": cam.fall_guard.enabled,
                        "calibration": cam.fall_guard.get_calibration_dict(),
                        "vandalism_enabled": cam.vandalism.enabled,
                        "smoking_enabled": cam.smoking.enabled,
                    }
                    for cam in self.cameras.values()
                ],
            }
            if self._gpu_saved:
                data["gpu_worker"] = gpu.settings()
            temp_path = CONFIG_FILE.with_suffix(".tmp")
            try:
                with open(temp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                temp_path.replace(CONFIG_FILE)
            except Exception as e:
                print(f"[!] Error saving {CONFIG_FILE}: {e}")

    # ---- camera CRUD ----
    def add_camera(
        self,
        camera_id: Optional[str],
        name: str,
        url: str,
        target_width: Optional[int] = None,
        fall_guard_enabled: Optional[bool] = None,
        vandalism_enabled: Optional[bool] = None,
        smoking_enabled: Optional[bool] = None,
    ) -> CameraStream:
        if camera_id and not CAMERA_ID_RE.match(camera_id):
            raise ValueError("camera id may only contain letters, digits, '_' and '-' (max 64)")
        cam_id = camera_id if camera_id else f"cam_{uuid.uuid4().hex[:8]}"
        width = target_width or self.grid_settings["target_width"]
        with self._lock:
            old = self.cameras.get(cam_id)
            url = restore_masked_url(url, old.rtsp_url if old else None)
            if fall_guard_enabled is None:
                fall_guard_enabled = old.fall_guard.enabled if old else self.grid_settings.get("fall_guard_global", False)
            if vandalism_enabled is None:
                vandalism_enabled = old.vandalism.enabled if old else False
            if smoking_enabled is None:
                smoking_enabled = old.smoking.enabled if old else False
            cam = CameraStream(
                camera_id=cam_id,
                name=name,
                rtsp_url=url,
                target_width=width,
                fall_guard_enabled=fall_guard_enabled,
                calibration=old.fall_guard.get_calibration_dict() if old else None,
                on_fall_alert=self.on_camera_fall_alert,
                vandalism_enabled=vandalism_enabled,
                smoking_enabled=smoking_enabled,
            )
            if old is not None:
                old.stop()
                cam.adopt_viewers(old)
            self.cameras[cam_id] = cam
            cam.start()
        self.save_config()
        self._changed()
        return cam

    def remove_camera(self, camera_id: str):
        with self._lock:
            cam = self.cameras.pop(camera_id, None)
        if cam:
            cam.stop()
        self.save_config()
        self._changed()

    def reorder(self, ids: List[str]):
        with self._lock:
            ordered = {i: self.cameras[i] for i in ids if i in self.cameras}
            for i, cam in self.cameras.items():
                ordered.setdefault(i, cam)
            self.cameras = ordered
        self.save_config()
        self._changed()

    def get_camera(self, camera_id: str) -> Optional[CameraStream]:
        return self.cameras.get(camera_id)

    def list_cameras(self) -> List[dict]:
        with self._lock:
            cams = list(self.cameras.values())
        return [cam.get_info() for cam in cams]

    def stats(self) -> Dict[str, dict]:
        with self._lock:
            cams = list(self.cameras.values())
        return {cam.camera_id: cam.get_stats() for cam in cams}

    # ---- settings + toggles ----
    def set_global_target_width(self, width: int):
        self.grid_settings["target_width"] = max(160, min(3840, width))
        with self._lock:
            for cam in self.cameras.values():
                cam.set_target_width(self.grid_settings["target_width"])
        self.save_config()
        self._changed()

    def set_grid_dimension(self, n: int):
        self.grid_settings["grid_n"] = max(1, min(6, n))
        self.save_config()
        self._changed()

    def set_global_fall_guard(self, enabled: bool):
        self.grid_settings["fall_guard_global"] = enabled
        with self._lock:
            for cam in self.cameras.values():
                cam.set_fall_guard(enabled)
        self.save_config()
        self._changed()

    def _toggle(self, camera_id: str, fn: Callable[[CameraStream], None]):
        with self._lock:
            cam = self.cameras.get(camera_id)
            if cam:
                fn(cam)
        self.save_config()
        self._changed()

    def set_camera_fall_guard(self, camera_id: str, enabled: bool):
        self._toggle(camera_id, lambda c: c.set_fall_guard(enabled))

    def set_camera_vandalism(self, camera_id: str, enabled: bool):
        self._toggle(camera_id, lambda c: c.set_vandalism(enabled))

    def set_camera_smoking(self, camera_id: str, enabled: bool):
        self._toggle(camera_id, lambda c: c.set_smoking(enabled))

    def set_camera_calibration(self, camera_id: str, cal_data: Optional[dict]):
        self._toggle(camera_id, lambda c: c.set_calibration(cal_data))

    def shutdown(self):
        with self._lock:
            cams = list(self.cameras.values())
            self.cameras.clear()
        for cam in cams:  # signal everything first, then release (fast exit)
            cam._stop_event.set()
            cam.fall_guard._stop_event.set()
            cam.vandalism.stop()
            cam.smoking.stop()
        for cam in cams:
            with cam._cond:
                cam._cond.notify_all()


fleet = CameraFleetManager()
