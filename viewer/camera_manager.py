import os
import re
import json
import time
import uuid
import threading
from pathlib import Path
from enum import Enum
from typing import Dict, List, Optional, Tuple, Generator, Callable
import cv2
import numpy as np

from fall_guard.calibration import CubeCalibration
from fall_guard.engine import CameraFallProcessor
from vandalism_guard.engine import CameraVandalismProcessor
from smoking_guard.engine import CameraSmokingProcessor

# Global FFmpeg settings for low latency & TLS certificate handling
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|tls_verify;0|fflags;nobuffer|flags;low_delay|stimeout;5000000"
)

VIEWER_DIR = Path(__file__).resolve().parent
ROOT_DIR = VIEWER_DIR.parent
CONFIG_DIR = ROOT_DIR / "config"
CONFIG_FILE = CONFIG_DIR / "cameras.json"


def mask_url_credentials(url: str) -> str:
    """Masks plaintext passwords in RTSP URLs for API responses and logs."""
    return re.sub(r'(://[^:/]+):([^@]+)@', r'\1:***@', url)


class CameraState(str, Enum):
    STOPPED = "STOPPED"
    CONNECTING = "CONNECTING"
    LIVE = "LIVE"
    RECONNECTING = "RECONNECTING"


class CameraStream:
    """
    High-performance RTSP camera reader with:
    - Dedicated worker thread (non-blocking).
    - Event-driven Condition Variable frame broadcast (zero latency).
    - Asynchronous Fall Guard AI detection (pose tracking & fall alerts).
    - Dynamic stream switching (?stream=0 vs ?stream=1).
    - Turbo JPEG compression (FAST_DCT).
    """
    def __init__(
        self,
        camera_id: str,
        name: str,
        rtsp_url: str,
        target_width: int = 640,
        reconnect_interval_sec: float = 3.0,
        jpeg_quality: int = 75,
        idle_timeout_sec: float = 30.0,
        fall_guard_enabled: bool = False,
        calibration: Optional[dict] = None,
        on_fall_alert: Optional[Callable[[dict], None]] = None,
        vandalism_enabled: bool = False,
        smoking_enabled: bool = False,
    ):
        self.camera_id = camera_id
        self.name = name
        self.rtsp_url = rtsp_url
        self.target_width = target_width
        self.reconnect_interval_sec = reconnect_interval_sec
        self.jpeg_quality = jpeg_quality
        self.idle_timeout_sec = idle_timeout_sec
        self.on_fall_alert = on_fall_alert

        self._url_changed = False
        self.state = CameraState.STOPPED
        self.fps = 0.0
        self.original_resolution: Tuple[int, int] = (0, 0)
        self.scaled_resolution: Tuple[int, int] = (0, 0)
        self.paused = False
        self._restart_requested = False

        # Integrated Fall Guard Processor (runs on separate thread)
        self.fall_guard = CameraFallProcessor(
            camera_id=self.camera_id,
            target_fps=8.0,
            on_fall_callback=self._handle_fall_alert,
        )
        if calibration:
            self.set_calibration(calibration)
        if fall_guard_enabled:
            self.fall_guard.set_enabled(True)

        # Vandalism Guard (VideoMAE clip classifier, own thread, shared model)
        self.vandalism = CameraVandalismProcessor(
            camera_id=self.camera_id,
            on_alert_callback=self._handle_fall_alert,
        )
        if vandalism_enabled:
            self.vandalism.set_enabled(True)

        # Smoking Guard (YOLO11s person crops + SigLIP, own thread, shared model)
        self.smoking = CameraSmokingProcessor(
            camera_id=self.camera_id,
            on_alert_callback=self._handle_fall_alert,
        )
        if smoking_enabled:
            self.smoking.set_enabled(True)

        # Threading & frame notification
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._new_frame_cond = threading.Condition(self._frame_lock)
        self._frame_seq = 0
        self._latest_jpeg: Optional[bytes] = None
        self._latest_frame_raw: Optional[np.ndarray] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

        # Viewer subscription tracking
        self._subscriber_count = 0
        self._last_subscriber_time = time.time()
        self._sub_lock = threading.Lock()

    def _handle_fall_alert(self, alert_data: dict):
        alert_data["camera_name"] = self.name
        if self.on_fall_alert:
            self.on_fall_alert(alert_data)

    def set_fall_guard(self, enabled: bool):
        self.fall_guard.set_enabled(enabled)

    def set_vandalism(self, enabled: bool):
        self.vandalism.set_enabled(enabled)

    def set_smoking(self, enabled: bool):
        self.smoking.set_enabled(enabled)

    def _run_ai(self, frame: np.ndarray, ts: float, raw: Optional[np.ndarray] = None) -> np.ndarray:
        """Submit a frame to the enabled AI processors (non-blocking) and return the annotated frame.
        `raw` is the full-resolution frame; smoking detection crops people from it."""
        if self.fall_guard.enabled:
            self.fall_guard.submit_frame(frame, ts)
        if self.vandalism.enabled:
            self.vandalism.submit_frame(frame, ts)
        if self.smoking.enabled:
            self.smoking.submit_frame(raw if raw is not None else frame, ts)
        return self._annotate(frame)

    def _annotate(self, frame: np.ndarray) -> np.ndarray:
        out = self.vandalism.annotate_frame(self.fall_guard.annotate_frame(frame))
        return self.smoking.annotate_frame(out)

    def _reset_ai_state(self):
        self.fall_guard.detector.states.clear()
        with self.fall_guard._annot_lock:
            self.fall_guard._latest_annotations = None
        self.vandalism.reset()
        self.smoking.reset()

    def set_calibration(self, cal_data: Optional[dict]):
        cfg = CubeCalibration.from_dict(cal_data) if cal_data else None
        self.fall_guard.set_calibration(cfg)

    def is_video_file(self) -> bool:
        u = self.rtsp_url.strip()
        if u.startswith(("video:", "file:")):
            return True
        return not u.startswith(("rtsp://", "rtsps://", "http://", "https://", "test:"))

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

    def get_effective_url(self, target_w: Optional[int] = None) -> str:
        w = target_w if target_w is not None else self.target_width
        url = self.rtsp_url
        if "stream=0" in url or "stream=1" in url:
            # If target resolution > 640, request high-res stream 0 (2688x1520)
            # If target resolution <= 640, request low-res stream 1 (640x360) to save 90% bandwidth
            desired_stream = "stream=0" if w > 640 else "stream=1"
            return re.sub(r'stream=[01]', desired_stream, url)
        return url

    def set_target_width(self, width: int):
        old_url = self.get_effective_url()
        self.target_width = max(160, min(2688, width))
        new_url = self.get_effective_url()
        if old_url != new_url:
            self._url_changed = True

    def start(self):
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._stop_event.clear()
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name=f"cam-stream-{self.camera_id}")
            self._worker_thread.start()

    def stop(self):
        self._stop_event.set()
        if self._cap:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.fall_guard.stop()
        self.vandalism.stop()
        self.smoking.stop()
        with self._new_frame_cond:
            self._new_frame_cond.notify_all()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=0.1)
        self.state = CameraState.STOPPED

    def subscribe(self):
        with self._sub_lock:
            self._subscriber_count += 1
            self._last_subscriber_time = time.time()
        self.start()

    def unsubscribe(self):
        with self._sub_lock:
            self._subscriber_count = max(0, self._subscriber_count - 1)
            self._last_subscriber_time = time.time()

    def get_info(self) -> dict:
        return {
            "id": self.camera_id,
            "name": self.name,
            "url": mask_url_credentials(self.rtsp_url),
            "raw_url": self.rtsp_url,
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
            "subscribers": self._subscriber_count,
            "fall_guard_enabled": self.fall_guard.enabled,
            "calibration": self.fall_guard.get_calibration_dict(),
            "is_video_file": self.is_video_file(),
            "paused": self.paused,
            **self.vandalism.get_info(),
            **self.smoking.get_info(),
        }

    def get_latest_jpeg(self) -> bytes:
        with self._frame_lock:
            if self._latest_jpeg is not None:
                return self._latest_jpeg
            return self._generate_placeholder_jpeg("Connecting...")

    def get_latest_raw(self) -> Optional[np.ndarray]:
        with self._frame_lock:
            if self._latest_frame_raw is not None:
                return self._latest_frame_raw.copy()
            return None

    def wait_for_next_frame(self, last_seq: int, timeout: float = 1.0) -> Tuple[Optional[bytes], int]:
        with self._new_frame_cond:
            if self._frame_seq == last_seq and not self._stop_event.is_set():
                self._new_frame_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._frame_seq

    def generate_mjpeg_stream(self) -> Generator[bytes, None, None]:
        self.subscribe()
        last_seq = -1
        try:
            while not self._stop_event.is_set():
                frame_bytes, seq = self.wait_for_next_frame(last_seq, timeout=0.5)
                if frame_bytes is None:
                    frame_bytes = self._generate_placeholder_jpeg("Connecting...")

                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
        finally:
            self.unsubscribe()

    def _worker_loop(self):
        if self.rtsp_url.startswith("test:"):
            self._run_mock_stream()
            return
        if self.is_video_file():
            self._run_video_file_stream()
            return

        while not self._stop_event.is_set():
            with self._sub_lock:
                if self._subscriber_count == 0:
                    if (time.time() - self._last_subscriber_time) > self.idle_timeout_sec:
                        self.state = CameraState.STOPPED
                        return

            self.state = CameraState.CONNECTING
            self._url_changed = False
            effective_url = self.get_effective_url()
            cap = cv2.VideoCapture(effective_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap = cap

            if not cap.isOpened():
                self.state = CameraState.RECONNECTING
                with self._frame_lock:
                    self._latest_jpeg = self._generate_placeholder_jpeg("Connection Failed")
                    self._frame_seq += 1
                    self._new_frame_cond.notify_all()

                self._interruptible_sleep(self.reconnect_interval_sec)
                continue

            self.state = CameraState.LIVE
            frame_count = 0
            start_time = time.time()

            while not self._stop_event.is_set() and cap.isOpened():
                if self._url_changed:
                    break

                ret, raw_frame = cap.read()
                if not ret or raw_frame is None:
                    break

                orig_h, orig_w = raw_frame.shape[:2]
                self.original_resolution = (orig_w, orig_h)
                now_ts = time.time()

                # Aspect-ratio downscale
                scaled_frame = self._downscale_preserve_aspect(raw_frame)

                # Submit to AI processors asynchronously (non-blocking)
                display_frame = self._run_ai(scaled_frame, now_ts, raw=raw_frame)

                jpeg_bytes = self._encode_jpeg(display_frame)

                frame_count += 1
                elapsed = now_ts - start_time
                if elapsed >= 1.0:
                    self.fps = frame_count / elapsed
                    frame_count = 0
                    start_time = now_ts

                with self._frame_lock:
                    self._latest_jpeg = jpeg_bytes
                    self._latest_frame_raw = display_frame
                    self._frame_seq += 1
                    self._new_frame_cond.notify_all()

            cap.release()
            self._cap = None
            self.state = CameraState.RECONNECTING
            self.fps = 0.0
            with self._frame_lock:
                self._latest_jpeg = self._generate_placeholder_jpeg("Disconnected (Retrying)")
                self._frame_seq += 1
                self._new_frame_cond.notify_all()

            self._interruptible_sleep(self.reconnect_interval_sec)

    def _downscale_preserve_aspect(self, frame: np.ndarray) -> np.ndarray:
        orig_h, orig_w = frame.shape[:2]
        if self.target_width <= 0:
            self.scaled_resolution = (orig_w, orig_h)
            return frame

        new_w = self.target_width
        new_h = max(1, int(orig_h * (new_w / orig_w)))
        self.scaled_resolution = (new_w, new_h)

        if new_w == orig_w and new_h == orig_h:
            return frame

        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    def _encode_jpeg(self, frame: np.ndarray) -> bytes:
        encode_params = [
            int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality,
            int(cv2.IMWRITE_JPEG_OPTIMIZE), 0,
        ]
        success, buffer = cv2.imencode(".jpg", frame, encode_params)
        return buffer.tobytes() if success else b""

    def _generate_placeholder_jpeg(self, status: str) -> bytes:
        w = self.target_width if self.target_width > 0 else 640
        h = max(180, int(w * (9 / 16)))

        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (20, 22, 28)

        cv2.rectangle(img, (2, 2), (w - 3, h - 3), (50, 54, 65), 1)
        cv2.putText(img, self.name, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA)
        cv2.putText(img, status, (18, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 158, 11), 1, cv2.LINE_AA)

        return self._encode_jpeg(img)

    def _interruptible_sleep(self, duration: float):
        self._stop_event.wait(timeout=duration)

    def _run_video_file_stream(self):
        """Plays a local video file at real-time FPS with loop, pause, and restart controls."""
        video_path = self._resolve_video_path()
        while not self._stop_event.is_set():
            if not Path(video_path).exists():
                self.state = CameraState.RECONNECTING
                with self._frame_lock:
                    self._latest_jpeg = self._generate_placeholder_jpeg(f"File not found: {Path(video_path).name}")
                    self._frame_seq += 1
                    self._new_frame_cond.notify_all()
                self._interruptible_sleep(2.0)
                video_path = self._resolve_video_path()
                continue

            # Prefer CAP_MSMF on Windows for local files so we never contend with FFMPEG RTSP open locks
            if os.name == "nt":
                cap = cv2.VideoCapture(video_path, cv2.CAP_MSMF)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(video_path)
            else:
                cap = cv2.VideoCapture(video_path)
            self._cap = cap
            if not cap.isOpened():
                self.state = CameraState.RECONNECTING
                self._interruptible_sleep(2.0)
                continue

            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if src_fps < 5.0 or src_fps > 60.0:
                src_fps = 25.0
            frame_interval = 1.0 / src_fps

            self.state = CameraState.LIVE
            frame_count = 0
            stat_start = time.time()
            last_raw = None

            while not self._stop_event.is_set() and cap.isOpened():
                t0 = time.time()

                if self._restart_requested:
                    self._restart_requested = False
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._reset_ai_state()

                if self.paused and last_raw is not None:
                    scaled = self._downscale_preserve_aspect(last_raw)
                    display_frame = self._annotate(scaled)
                    jpeg_bytes = self._encode_jpeg(display_frame)
                    with self._frame_lock:
                        self._latest_jpeg = jpeg_bytes
                        self._latest_frame_raw = display_frame
                        self._frame_seq += 1
                        self._new_frame_cond.notify_all()
                    self._interruptible_sleep(0.08)
                    continue

                ret, raw_frame = cap.read()
                if not ret or raw_frame is None:
                    # Seamless loop back to start
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._reset_ai_state()
                    ret, raw_frame = cap.read()
                    if not ret or raw_frame is None:
                        break

                last_raw = raw_frame
                orig_h, orig_w = raw_frame.shape[:2]
                self.original_resolution = (orig_w, orig_h)
                now_ts = time.time()

                scaled = self._downscale_preserve_aspect(raw_frame)
                display_frame = self._run_ai(scaled, now_ts, raw=raw_frame)

                jpeg_bytes = self._encode_jpeg(display_frame)

                frame_count += 1
                elapsed = now_ts - stat_start
                if elapsed >= 1.0:
                    self.fps = frame_count / elapsed
                    frame_count = 0
                    stat_start = now_ts

                with self._frame_lock:
                    self._latest_jpeg = jpeg_bytes
                    self._latest_frame_raw = display_frame
                    self._frame_seq += 1
                    self._new_frame_cond.notify_all()

                proc_dt = time.time() - t0
                sleep_dt = frame_interval - proc_dt
                if sleep_dt > 0.001:
                    self._stop_event.wait(timeout=sleep_dt)

            cap.release()
            self._cap = None
            self.fps = 0.0
            self._interruptible_sleep(0.5)

    def _run_mock_stream(self):
        """Synthetic test feed generator."""
        self.state = CameraState.LIVE
        orig_w, orig_h = 2688, 1520
        self.original_resolution = (orig_w, orig_h)
        pos_x = 50
        speed = 20

        frame_count = 0
        start_time = time.time()

        while not self._stop_event.is_set():
            frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
            frame[:] = (22, 24, 30)

            pos_x = (pos_x + speed) % (orig_w - 350)
            cv2.rectangle(frame, (pos_x, 400), (pos_x + 300, 700), (37, 99, 235), -1)
            cv2.circle(frame, (pos_x + 150, 550), 50, (255, 255, 255), -1)

            cv2.putText(frame, f"[TEST FEED] {self.name}", (100, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 4)
            cv2.putText(frame, f"Original: {orig_w}x{orig_h} (16:9)", (100, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (16, 185, 129), 3)
            cv2.putText(frame, f"Time: {time.strftime('%H:%M:%S')}", (100, 900), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (200, 200, 200), 3)

            scaled = self._downscale_preserve_aspect(frame)

            now_ts = time.time()
            display_frame = self._run_ai(scaled, now_ts)

            jpeg_bytes = self._encode_jpeg(display_frame)

            frame_count += 1
            elapsed = now_ts - start_time
            if elapsed >= 1.0:
                self.fps = frame_count / elapsed
                frame_count = 0
                start_time = now_ts

            with self._frame_lock:
                self._latest_jpeg = jpeg_bytes
                self._latest_frame_raw = display_frame
                self._frame_seq += 1
                self._new_frame_cond.notify_all()

            time.sleep(1.0 / 30.0)


class CameraFleetManager:
    """
    Fleet manager coordinating streams, Fall Guard AI, and JSON persistence.
    """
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
        self._lock = threading.Lock()
        CONFIG_DIR.mkdir(exist_ok=True)
        self.load_config()

    def add_alert_listener(self, cb: Callable[[dict], None]):
        with self._lock:
            if cb not in self._alert_listeners:
                self._alert_listeners.append(cb)

    def on_camera_fall_alert(self, alert_data: dict):
        with self._lock:
            self.fall_alerts_history.append(alert_data)
            if len(self.fall_alerts_history) > 100:
                self.fall_alerts_history.pop(0)
            listeners = list(self._alert_listeners)
        for cb in listeners:
            try:
                cb(alert_data)
            except Exception as e:
                pass

    def load_config(self):
        if CONFIG_FILE.exists():
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.grid_settings = data.get("settings", self.grid_settings)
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

    def _init_from_env(self):
        env_urls_str = os.getenv("RTSP_URLS", "")
        urls = [u.strip().strip('"').strip("'") for u in env_urls_str.split(",") if u.strip()]
        if not urls:
            urls = ["test:1", "test:2", "test:3", "test:4"]

        for i, url in enumerate(urls):
            cam_id = f"cam_{i+1}"
            name = f"Camera {i+1}"
            cam = CameraStream(
                camera_id=cam_id,
                name=name,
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
            temp_path = CONFIG_FILE.with_suffix(".tmp")
            try:
                with open(temp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                temp_path.replace(CONFIG_FILE)
            except Exception as e:
                print(f"[!] Error saving {CONFIG_FILE}: {e}")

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
        cam_id = camera_id if camera_id else f"cam_{uuid.uuid4().hex[:8]}"
        width = target_width or self.grid_settings["target_width"]
        fg_enabled = (
            fall_guard_enabled
            if fall_guard_enabled is not None
            else self.grid_settings.get("fall_guard_global", False)
        )

        with self._lock:
            existing_cal = None
            existing_vandal = False
            existing_smoke = False
            if cam_id in self.cameras:
                existing_cal = self.cameras[cam_id].fall_guard.get_calibration_dict()
                existing_vandal = self.cameras[cam_id].vandalism.enabled
                existing_smoke = self.cameras[cam_id].smoking.enabled
                self.cameras[cam_id].stop()
            if vandalism_enabled is None:
                vandalism_enabled = existing_vandal
            if smoking_enabled is None:
                smoking_enabled = existing_smoke

            cam = CameraStream(
                camera_id=cam_id,
                name=name,
                rtsp_url=url,
                target_width=width,
                fall_guard_enabled=fg_enabled,
                calibration=existing_cal,
                on_fall_alert=self.on_camera_fall_alert,
                vandalism_enabled=vandalism_enabled,
                smoking_enabled=smoking_enabled,
            )
            self.cameras[cam_id] = cam
            cam.start()

        self.save_config()
        return cam

    def remove_camera(self, camera_id: str):
        with self._lock:
            cam = self.cameras.pop(camera_id, None)
            if cam:
                cam.stop()
        self.save_config()

    def get_camera(self, camera_id: str) -> Optional[CameraStream]:
        with self._lock:
            return self.cameras.get(camera_id)

    def list_cameras(self) -> List[dict]:
        with self._lock:
            return [cam.get_info() for cam in self.cameras.values()]

    def set_global_target_width(self, width: int):
        self.grid_settings["target_width"] = max(160, min(2688, width))
        with self._lock:
            for cam in self.cameras.values():
                cam.set_target_width(self.grid_settings["target_width"])
        self.save_config()

    def set_grid_dimension(self, n: int):
        self.grid_settings["grid_n"] = max(1, min(6, n))
        self.save_config()

    def set_global_fall_guard(self, enabled: bool):
        self.grid_settings["fall_guard_global"] = enabled
        with self._lock:
            for cam in self.cameras.values():
                cam.set_fall_guard(enabled)
        self.save_config()

    def set_camera_fall_guard(self, camera_id: str, enabled: bool):
        with self._lock:
            cam = self.cameras.get(camera_id)
            if cam:
                cam.set_fall_guard(enabled)
        self.save_config()

    def set_camera_vandalism(self, camera_id: str, enabled: bool):
        with self._lock:
            cam = self.cameras.get(camera_id)
            if cam:
                cam.set_vandalism(enabled)
        self.save_config()

    def set_camera_smoking(self, camera_id: str, enabled: bool):
        with self._lock:
            cam = self.cameras.get(camera_id)
            if cam:
                cam.set_smoking(enabled)
        self.save_config()

    def set_camera_calibration(self, camera_id: str, cal_data: Optional[dict]):
        with self._lock:
            cam = self.cameras.get(camera_id)
            if cam:
                cam.set_calibration(cal_data)
        self.save_config()

    def shutdown(self):
        with self._lock:
            # Signal and release all cameras simultaneously in parallel
            for cam in list(self.cameras.values()):
                cam._stop_event.set()
                cam.fall_guard._stop_event.set()
                cam.vandalism.stop()
                cam.smoking.stop()
                with cam._new_frame_cond:
                    cam._new_frame_cond.notify_all()
                if cam._cap:
                    try:
                        cam._cap.release()
                    except Exception:
                        pass
                    cam._cap = None
            self.cameras.clear()


fleet = CameraFleetManager()
