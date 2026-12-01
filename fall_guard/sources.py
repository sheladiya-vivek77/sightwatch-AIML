"""Video sources.

LiveSource (RTSP/webcam): background thread keeps only the LATEST frame and
reconnects automatically. A slow detector therefore skips frames instead of
building a delay, so alerts are never late.

FileSource: reads sequentially (nothing skipped except the stride) and uses
video time as the clock, so results do not depend on how fast your PC is.
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from pathlib import Path

import cv2

try:
    import av
    HAS_AV = True
except ImportError:
    HAS_AV = False

log = logging.getLogger(__name__)


def is_live(source) -> bool:
    if isinstance(source, int):
        return True
    s = str(source).strip().lower()
    return s.isdigit() or s.startswith(("rtsp://", "rtsps://", "rtmp://", "http://", "https://"))


class LiveSource:
    live = True
    finished = False

    def __init__(self, source, name: str):
        self.source = int(source) if str(source).strip().isdigit() else source
        self.name = name
        self._cond = threading.Condition()
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._consumed = 0
        self._last_seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"reader-{name}")
        self._thread.start()

    @property
    def dropped(self) -> int:
        return self._seq - self._consumed

    def _open(self):
        backend = cv2.CAP_FFMPEG if isinstance(self.source, str) else cv2.CAP_ANY
        if isinstance(self.source, str) and self.source.lower().startswith(("rtsp://", "rtsps://")):
            # Enable TCP transport and disable TLS verification for self-signed certificates
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|tls_verify;0|stimeout;5000000"
        cap = cv2.VideoCapture(self.source, backend)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _run_pyav(self):
        backoff = 1.0
        opts = {
            "rtsp_transport": "tcp",
            "tls_verify": "0",
            "stimeout": "5000000",
        }
        while not self._stop.is_set():
            container = None
            try:
                log.info("[%s] connecting stream (PyAV TCP, tls_verify=0)...", self.name)
                container = av.open(self.source, mode="r", options=opts)
                video_streams = container.streams.video
                if not video_streams:
                    raise IOError(f"No video streams found in {self.source}")
                stream = video_streams[0]
                stream.thread_type = "AUTO"
                log.info("[%s] stream connected (%dx%d)", self.name, stream.width, stream.height)
                backoff = 1.0

                for packet in container.demux(stream):
                    if self._stop.is_set():
                        break
                    for frame in packet.decode():
                        if self._stop.is_set():
                            break
                        img = frame.to_ndarray(format="bgr24")
                        with self._cond:
                            self._frame, self._ts = img, time.time()
                            self._seq += 1
                            self._cond.notify_all()
            except Exception as e:
                if not self._stop.is_set():
                    log.warning("[%s] stream error: %s, retry in %.0fs", self.name, e, backoff)
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, 30.0)
            finally:
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass
            if not self._stop.is_set():
                self._stop.wait(1.0)

    def _run(self):
        is_rtsp = isinstance(self.source, str) and self.source.lower().startswith(("rtsp://", "rtsps://"))
        if HAS_AV and is_rtsp:
            return self._run_pyav()

        backoff = 1.0
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                log.warning("[%s] cannot open stream, retry in %.0fs", self.name, backoff)
                cap.release()
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 30.0)
                continue
            log.info("[%s] stream connected", self.name)
            backoff = 1.0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    log.warning("[%s] stream read failed, reconnecting", self.name)
                    break
                with self._cond:
                    self._frame, self._ts = frame, time.time()
                    self._seq += 1
                    self._cond.notify_all()
            cap.release()
            self._stop.wait(1.0)

    def read(self, timeout: float = 2.0):
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != self._last_seq, timeout):
                return False, None, 0.0
            self._consumed += 1
            self._last_seq = self._seq
            return True, self._frame, self._ts

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=3.0)


class FileSource:
    live = False
    dropped = 0

    def __init__(self, path: str, process_fps: float):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video file: {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and not math.isnan(fps) and fps > 1 else 25.0
        self.stride = max(1, round(self.fps / max(process_fps, 1.0)))
        self.idx = 0
        self.finished = False

    def read(self, timeout: float = 0.0):
        ok, frame = self.cap.read()
        if not ok:
            self.finished = True
            return False, None, 0.0
        ts = self.idx / self.fps
        for _ in range(self.stride - 1):
            if not self.cap.grab():
                break
        self.idx += self.stride
        return True, frame, ts

    def close(self):
        self.cap.release()


def open_source(source, name: str, process_fps: float):
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
    if is_live(source):
        return LiveSource(source, name)
    if not Path(str(source)).exists():
        raise FileNotFoundError(f"Video file not found: {source}")
    return FileSource(str(source), process_fps)
