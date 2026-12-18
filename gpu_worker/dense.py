"""
Checking every frame on the GPU server: helpers the vandalism and smoking engines share.

On this PC the models see a few frames a second, which is all a CPU can afford. With a GPU server
they check as many frames as the server and the upload link can take:

  Pacer   how many requests are kept in flight. Several requests in flight hide the
          network's round trip; too many only queue up on the server. The number grows while
          answers come back quickly and is cut as soon as they slow down (additive increase,
          multiplicative decrease on latency, like TCP), so cameras share the GPU and the link
          and no camera's results fall behind its video. "Quickly" is measured against the
          answer time without the server's queue (the server reports how long each request
          waited there): otherwise, with the server busy for a while, a long wait would come to
          look normal and the queue would keep growing (seconds behind the video).
  Share   one Pacer per model for all cameras together (they all queue at the same server, behind
          the same upload link), its total split evenly between the cameras checking frames.
          With a pacer each, cameras drifted apart: one checked every frame, its neighbour 1 in 3.
  Meter   events per second over the last few seconds (checks done, for the UI).
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Dict, Optional, Tuple


class Pacer:
    """Requests in flight (for one model: see Share), steered by how long answers take."""

    def __init__(self, start: float = 2.0, high: float = 16.0, low: float = 1.0,
                 min_target_s: float = 0.6, base_window_s: float = 30.0) -> None:
        self.size = float(start)
        self.high = float(high)
        self.low = float(low)
        self.min_target_s = min_target_s
        self._ssthresh = float("inf")      # grow fast (one more per answer) until the first slowdown
        self._cut_at = 0.0
        self._base_window_s = base_window_s
        self._mins: deque = deque()        # (time, latency), increasing latencies: a sliding minimum

    @property
    def window(self) -> int:
        return max(1, int(self.size))

    def base(self) -> Optional[float]:
        """Fastest answer of the last 30 s, less its wait in the server's queue: the link's round
        trip plus the model's time."""
        return self._mins[0][1] if self._mins else None

    def target(self) -> float:
        """Answers slower than this mean requests are queueing (on the server or the link)."""
        base = self.base()
        return self.min_target_s if base is None else max(self.min_target_s, 1.5 * base + 0.25)

    def on_answer(self, latency: float, queued: Optional[float] = None) -> None:
        """latency: s from sending to the answer; queued: s of it the request waited in the
        server's queue (None: the server does not say)."""
        now = time.monotonic()
        own = latency if queued is None else max(0.0, latency - queued)
        while self._mins and self._mins[-1][1] >= own:
            self._mins.pop()
        self._mins.append((now, own))
        while self._mins and now - self._mins[0][0] > self._base_window_s:
            self._mins.popleft()
        if latency <= self.target():
            step = 1.0 if self.size < self._ssthresh else 1.0 / self.size
            self.size = min(self.high, self.size + step)
        elif now - self._cut_at > latency:  # at most one cut per round trip
            self._cut(now, 0.7)

    def on_failure(self) -> None:
        now = time.monotonic()
        if now - self._cut_at > 1.0:
            self._cut(now, 0.5)

    def _cut(self, now: float, factor: float) -> None:
        self.size = max(self.low, self.size * factor)
        self._ssthresh = self.size
        self._cut_at = now


class Share:
    """Requests in flight for one model, all cameras together: one Pacer steers the total and
    each camera gets an even share of it (at least one request, so none stops). A camera that
    stops asking (switched off, gone) drops out after IDLE_S and the others share its part."""

    IDLE_S = 2.0

    def __init__(self, per_camera: int) -> None:
        self.per_camera = per_camera
        self.pacer = Pacer(start=2, high=per_camera)
        self._cams: Dict[str, Tuple[float, int]] = {}    # camera -> (last asked, requests in flight)
        self._lock = threading.Lock()

    def allowed(self, cam: str, inflight: int) -> int:
        """How many requests camera `cam` may have in flight now; it has `inflight`."""
        now = time.monotonic()
        with self._lock:
            self._cams[cam] = (now, inflight)
            for k in [k for k, (t, _) in self._cams.items() if now - t > self.IDLE_S]:
                del self._cams[k]
            n = len(self._cams)
            self.pacer.high = float(self.per_camera * n)
            total = self.pacer.window
            fair = -(-total // n)                        # rounded up
            others = sum(c for k, (_, c) in self._cams.items() if k != cam)
            # its fair share, less what the others hold beyond theirs (they come down as their
            # requests finish); never fewer than it has already, nor less than one
            return max(1, min(fair, max(inflight, total - others)))

    def leave(self, cam: str) -> None:
        with self._lock:
            self._cams.pop(cam, None)

    def window(self) -> int:
        """The total, all cameras together."""
        with self._lock:
            return self.pacer.window

    def on_answer(self, latency: float, queued: Optional[float] = None) -> None:
        with self._lock:
            self.pacer.on_answer(latency, queued)

    def on_failure(self) -> None:
        with self._lock:
            self.pacer.on_failure()


_shares: Dict[str, Share] = {}
_shares_lock = threading.Lock()


def share(model: str, per_camera: int) -> Share:
    """The process-wide Share for a model ("vandal", "smoke")."""
    with _shares_lock:
        s = _shares.get(model)
        if s is None:
            s = _shares[model] = Share(per_camera)
        return s


class Meter:
    """Events per second over the last `span` seconds. Thread-safe: an engine thread adds while
    the web server reads."""

    def __init__(self, span: float = 5.0) -> None:
        self.span = span
        self._t: deque = deque()
        self._start = time.monotonic()
        self._lock = threading.Lock()

    def add(self, n: int = 1) -> None:
        now = time.monotonic()
        with self._lock:
            for _ in range(n):
                self._t.append(now)
            self._prune(now)

    def rate(self) -> float:
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            return len(self._t) / max(1.0, min(self.span, now - self._start))

    def reset(self) -> None:
        with self._lock:
            self._t.clear()
            self._start = time.monotonic()

    def _prune(self, now: float) -> None:
        while self._t and now - self._t[0] > self.span:
            self._t.popleft()
