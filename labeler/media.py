"""Reading videos and images for the labelling studio. Frames shown for annotation and frames
written by the export come from the same reader, so a box drawn in the browser lands on exactly
the pixels that are exported."""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .store import IMAGE_EXTS, VIDEO_EXTS, LabelError


def read_image(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)   # works with any path
    if img is None:
        raise LabelError(f"Can't read the image '{path.name}'.")
    return img


def probe(path: Path) -> dict:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        h, w = read_image(path).shape[:2]
        return {"kind": "image", "w": w, "h": h, "fps": 0, "frames": 1, "duration": 0}
    if ext not in VIDEO_EXTS:
        raise LabelError(f"Unsupported file type '{ext}'.")
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise LabelError(f"Can't read the video '{path.name}'.")
        h, w = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        if not (1 <= fps <= 240):
            fps = 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n <= 0:                                  # some files don't say: count them
            n = 1
            while cap.grab():
                n += 1
    finally:
        cap.release()
    return {"kind": "video", "w": w, "h": h, "fps": round(fps, 3), "frames": n, "duration": round(n / fps, 3)}


class VideoReader:
    """One open video; reads frame f, decoding forward instead of seeking when f is just ahead."""

    def __init__(self, path: Path):
        self.path = path
        self.cap = cv2.VideoCapture(str(path))
        self.pos = 0                       # index of the frame the next read() returns
        self.lock = threading.Lock()

    def read(self, f: int) -> np.ndarray:
        with self.lock:
            if not (self.pos <= f <= self.pos + 48):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                self.pos = f
            frame = None
            while self.pos <= f:
                ok, frame = self.cap.read()
                if not ok:
                    frame = None
                    break
                self.pos += 1
            if frame is None:
                self.pos = 10 ** 9                 # force a seek next time
                raise LabelError(f"Frame {f} can't be read from '{self.path.name}'.", 404)
            return frame

    def close(self) -> None:
        with self.lock:
            self.cap.release()


class ReaderCache:
    def __init__(self, size: int = 6):
        self.size = size
        self._lock = threading.Lock()
        self._readers: "OrderedDict[str, VideoReader]" = OrderedDict()

    def frame(self, path: Path, f: int, kind: str) -> np.ndarray:
        if kind == "image":
            return read_image(path)
        key = str(path)
        with self._lock:
            r = self._readers.pop(key, None) or VideoReader(path)
            self._readers[key] = r
            while len(self._readers) > self.size:
                self._readers.popitem(last=False)[1].close()
        return r.read(f)

    def drop(self, path: Path) -> None:
        with self._lock:
            r = self._readers.pop(str(path), None)
        if r:
            r.close()


readers = ReaderCache()


def jpeg(img: np.ndarray, quality: int = 92, max_w: Optional[int] = None) -> bytes:
    if max_w and img.shape[1] > max_w:
        img = cv2.resize(img, (max_w, round(img.shape[0] * max_w / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise LabelError("Can't encode the frame.")
    return buf.tobytes()
