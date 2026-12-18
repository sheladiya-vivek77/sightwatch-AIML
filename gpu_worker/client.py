"""
SightWatch's side of the GPU worker: one shared WebSocket that the vandalism and smoking engines
use from their own threads. SightWatch always connects out, so nothing on its network is opened up.

  gpu.configure(url, token, enabled, fallback)   from the config file / Settings panel
  gpu.choose("vandal", local_ready)              -> "gpu" | "cpu" | None (wait for the worker)
  gpu.submit("vandal", blobs, ttl, **fields)     send a request, don't wait -> Request
  gpu.result(request)                            its answer (once request.future is done)
  gpu.call("vandal", blobs, timeout, **fields)   both in one: blocking request -> response dict
  gpu.status()                                   for the UI (sent with the 1 Hz stats)

With the worker online the engines check every frame they can (gpu_worker/dense.py): each camera
keeps several requests in flight (its even share of what the worker can take), so the network's
round trip does not limit how many frames are checked. The worker reports how busy its GPU is.

The connection thread reconnects with backoff. While the worker is unreachable the engines use this
PC's CPU, after OFFLINE_GRACE_S so that a short reconnect does not load the CPU models, unless the
fallback is switched off.
"""
from __future__ import annotations

import itertools
import json
import logging
import socket
import ssl
import threading
import time
from collections import deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Dict, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from .dense import Meter
from .protocol import PROTOCOL_VERSION, pack_request, split_key, worker_ws_url

log = logging.getLogger(__name__)

OFFLINE_GRACE_S = 15.0       # worker unreachable this long -> fall back to this PC's CPU
_CHECK_OF = {"smoke_det": "smoke", "smoke_crops": None}   # request op -> model whose checks it counts


class WorkerUnavailable(RuntimeError):
    """Not connected, or the connection dropped while the request was in flight."""


class WorkerError(RuntimeError):
    """The worker answered with an error, or did not answer in time.
    code: missing | not_ready | busy | timeout | expired | bad_request | failed"""

    def __init__(self, message: str, code: Optional[str] = None):
        super().__init__(message)
        self.code = code


class Request:
    """One request in flight. future resolves to the worker's answer (a dict) or fails with
    WorkerUnavailable when the connection drops."""

    __slots__ = ("rid", "op", "future", "sent", "nbytes")

    def __init__(self, rid: int, op: str, future: Future, sent: float, nbytes: int) -> None:
        self.rid, self.op, self.future, self.sent, self.nbytes = rid, op, future, sent, nbytes


def _host(url: str) -> str:
    try:
        return urlsplit(url if "://" in url else "https://" + url).hostname or url
    except ValueError:
        return url


def _describe(e: BaseException) -> str:
    from websockets.exceptions import ConnectionClosed, InvalidStatus, InvalidURI

    if isinstance(e, InvalidStatus):
        code = e.response.status_code
        return {
            401: "access key rejected",
            403: "access key rejected",
            404: "no SightWatch GPU server at this URL",
            502: "the tunnel is up but the GPU server is not running",
            530: "the tunnel is down: is the Colab notebook still running?",
        }.get(code, f"HTTP {code} from the Server URL")
    if isinstance(e, InvalidURI):
        return "invalid Server URL"
    if isinstance(e, socket.gaierror):
        return "URL not found (the Cloudflare URL changes every time the notebook starts)"
    if isinstance(e, ConnectionRefusedError):
        return "connection refused: is the GPU server running?"
    if isinstance(e, TimeoutError):
        return "timed out"
    if isinstance(e, ssl.SSLError):
        return f"TLS error: {e.reason or e}"
    if isinstance(e, ConnectionClosed):
        return "connection lost"
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


def _key_refused(e: BaseException) -> bool:
    from websockets.exceptions import InvalidStatus

    return isinstance(e, InvalidStatus) and e.response.status_code in (401, 403)


def _close_quietly(ws) -> None:
    try:
        ws.close()
    except Exception:
        pass


class GpuWorkerClient:
    def __init__(self) -> None:
        self.url = ""
        self.token = ""
        self.enabled = False
        self.fallback = True
        # Video files wait for the GPU server when it falls behind, so every frame is checked and a
        # file gives the same results every time it plays. Off (default): videos play smoothly and
        # get as many checks as the server can take, like live cameras.
        self.files_wait = False
        self.state = "off"                    # off | connecting | online | offline
        self.error: Optional[str] = None
        self.key_rejected = False             # the worker refused the access key (HTTP 401/403)
        self.hello: dict = {}
        self.models: Dict[str, str] = {}
        self.conn_id = 0                      # +1 per connection (worker frame caches are per connection)
        self.online_since: Optional[float] = None
        self.requests = 0
        self.failures = 0
        self._offline_since = time.time()
        self._ws = None
        self._pending: Dict[int, Future] = {}
        self._ops: Dict[int, str] = {}        # request id -> op, for the per-model check rates
        self._done = {"vandal": Meter(), "smoke": Meter()}    # answers per second, by model
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sent: deque = deque()           # (monotonic time, bytes) over the last 5 s
        self._load: Tuple[float, dict] = (0.0, {})   # the worker's last load report (monotonic time, msg)
        self._logged_err: Optional[str] = None

    # ------------------------------------------------------------------ settings
    @property
    def configured(self) -> bool:
        return self.enabled and bool(self.url) and bool(self.token)

    def configure(self, url: Optional[str] = None, token: Optional[str] = None,
                  enabled: Optional[bool] = None, fallback: Optional[bool] = None,
                  files_wait: Optional[bool] = None) -> None:
        with self._lock:
            if files_wait is not None:
                self.files_wait = bool(files_wait)
            before = (self.url, self.token, self.enabled)
            if url is not None:               # the Server URL may carry the access key (#key=...)
                self.url, key = split_key(url)
                token = key or token
            if token is not None:
                self.token = token.strip()
            if enabled is not None:
                self.enabled = bool(enabled)
            if fallback is not None:
                self.fallback = bool(fallback)
            changed = (self.url, self.token, self.enabled) != before
            ws = self._ws if changed else None
            if changed:
                self._offline_since = time.time()
                self.error = None
                self.key_rejected = False
                self._logged_err = None
                self.state = "connecting" if self.configured else "off"
        if not changed:
            return
        if ws is not None:                    # drop the old connection; the thread reconnects
            threading.Thread(target=_close_quietly, args=(ws,), daemon=True).start()
        if self.configured:
            self._ensure_thread()
        self._wake.set()

    def settings(self) -> dict:
        """What the config file stores (includes the token: never send this to a browser)."""
        return {"url": self.url, "token": self.token, "enabled": self.enabled, "fallback": self.fallback,
                "files_wait": self.files_wait}

    # ------------------------------------------------------------------ engines
    def choose(self, model: str, local_ready: bool) -> Optional[str]:
        """Where to run `model` now: "gpu", "cpu", or None to wait for the worker.

        local_ready: this PC already has the model loaded (switching to it costs nothing)."""
        if not self.configured:
            return "cpu"
        with self._lock:
            online = self.state == "online" and self._ws is not None
            state = self.models.get(model)
            fallback = self.fallback
            offline_for = time.time() - self._offline_since
        if online:
            if state == "ready":
                return "gpu"
            if state == "loading":            # the worker will have it shortly
                return "cpu" if fallback and local_ready else None
            return "cpu" if fallback else None   # the worker cannot run this model
        if fallback and (local_ready or offline_for >= OFFLINE_GRACE_S):
            return "cpu"
        return None

    def worker_info(self, model: str) -> dict:
        with self._lock:
            info = self.hello.get(model)
            return dict(info) if isinstance(info, dict) else {}

    def submit(self, op: str, blobs: Sequence[bytes] = (), ttl: float = 20.0, **fields) -> Request:
        """Send one request without waiting for its answer. Raises WorkerUnavailable.

        ttl: how long the caller will wait. The worker drops the request if it is still queued
        after that, instead of spending GPU time on an answer nobody waits for."""
        with self._lock:
            ws = self._ws
            if ws is None:
                raise WorkerUnavailable(self.error or "not connected")
            rid = next(self._ids)
            fut: Future = Future()
            self._pending[rid] = fut
            self._ops[rid] = op
        data = pack_request({"id": rid, "op": op, "ttl": round(ttl, 1), **fields}, blobs)
        # timed from before the upload: a slow upload link shows up in the answer time, so the
        # engines send less instead of queueing frames behind it
        sent = time.monotonic()
        try:
            with self._send_lock:
                ws.send(data)
        except Exception as e:
            with self._lock:
                self._pending.pop(rid, None)
                self._ops.pop(rid, None)
            raise WorkerUnavailable(_describe(e)) from None
        self._count(len(data))
        return Request(rid, op, fut, sent, len(data))

    def result(self, req: Request, timeout: Optional[float] = None) -> dict:
        """The answer to a submitted request. Raises WorkerUnavailable / WorkerError."""
        try:
            res = req.future.result(timeout)
        except FutureTimeout:
            self.abandon(req)
            self.failures += 1
            raise WorkerError(f"no answer within {timeout or 0:.0f} s", "timeout") from None
        if not res.get("ok"):
            self.failures += 1
            raise WorkerError(res.get("err") or "the worker reported an error", res.get("code"))
        return res

    def abandon(self, req: Request) -> None:
        """Stop waiting for a request (it timed out): a late answer is ignored."""
        with self._lock:
            self._pending.pop(req.rid, None)
            self._ops.pop(req.rid, None)

    def call(self, op: str, blobs: Sequence[bytes] = (), timeout: float = 20.0, **fields) -> dict:
        """Send one request and wait for its answer. Raises WorkerUnavailable / WorkerError."""
        return self.result(self.submit(op, blobs, ttl=timeout, **fields), timeout)

    # ------------------------------------------------------------------ UI
    def status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            while self._sent and now - self._sent[0][0] > 5.0:
                self._sent.popleft()
            ws = self._ws
            online = self.state == "online" and ws is not None
            rtt = getattr(ws, "latency", 0.0) if online else 0.0
            at, load = self._load
            load = load if online and now - at < 3 * 2.0 else {}   # the worker reports every 2 s
            return {
                "configured": self.configured,
                "enabled": self.enabled,
                "url": self.url,
                "has_token": bool(self.token),
                "key_rejected": self.key_rejected and self.configured,
                "fallback": self.fallback,
                "state": self.state if self.configured else "off",
                "err": self.error,
                "gpu": self.hello.get("gpu") if online else None,
                "models": dict(self.models) if online else {},
                "rtt": round(rtt * 1000) if rtt else None,
                "up_kbps": round(sum(n for _, n in self._sent) * 8 / 5.0 / 1000),
                "since": self.online_since,
                "files_wait": self.files_wait,
                # checks answered per second, all cameras together
                "checks": {m: round(meter.rate(), 1) for m, meter in self._done.items()} if online else {},
                # GPU utilisation % (NVIDIA driver), else the % of time a model batch was running
                "util": load.get("gpu"),
                "busy": load.get("busy"),
            }

    # ------------------------------------------------------------------ connection thread
    def _count(self, nbytes: int) -> None:
        now = time.monotonic()
        with self._lock:
            self.requests += 1
            self._sent.append((now, nbytes))
            while self._sent and now - self._sent[0][0] > 5.0:
                self._sent.popleft()

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="gpu-worker-link")
                self._thread.start()

    def _run(self) -> None:
        backoff = 1.0
        while True:
            with self._lock:
                configured, url, token = self.configured, self.url, self.token
            if not configured:
                self._wake.wait()
                self._wake.clear()
                continue
            self._wake.clear()
            was_online, err = self._session(url, token)
            with self._lock:
                current = self.configured and (url, token) == (self.url, self.token)
                if current:
                    self.state, self.error = "offline", err
                    if was_online:
                        self._offline_since = time.time()
            if not current:                   # settings changed: connect with the new ones now
                backoff = 1.0
                continue
            if was_online:
                log.warning("GPU worker disconnected: %s", err)
                backoff = 1.0
            elif err != self._logged_err:
                log.warning("GPU worker %s not reachable: %s (retrying)", _host(url), err)
            self._logged_err = err
            self._wake.wait(backoff)
            backoff = min(backoff * 2, 15.0)

    def _session(self, url: str, token: str) -> Tuple[bool, str]:
        """Connect and serve one connection until it ends. Returns (was online, reason it ended)."""
        from websockets.sync.client import connect

        try:
            target = worker_ws_url(url)
        except ValueError as e:
            return False, str(e)
        ws, online = None, False
        try:
            with connect(target, additional_headers={"Authorization": f"Bearer {token}",
                                                     "ngrok-skip-browser-warning": "1"},
                         user_agent_header="SightWatch", compression=None, open_timeout=20,
                         ping_interval=5, ping_timeout=20, close_timeout=2, max_size=4 << 20) as ws:
                hello = json.loads(ws.recv(timeout=20))
                if not isinstance(hello, dict) or hello.get("t") != "hello":
                    return False, "that address is not a SightWatch GPU worker"
                if hello.get("v") != PROTOCOL_VERSION:
                    return False, (f"the worker speaks protocol v{hello.get('v')}, SightWatch "
                                   f"v{PROTOCOL_VERSION}: run `python -m gpu_worker.pack` again and "
                                   "upload the new zip")
                with self._lock:
                    if not (self.configured and (url, token) == (self.url, self.token)):
                        return False, "settings changed"
                    self._ws = ws
                    self.conn_id += 1
                    self.hello = hello
                    self.models = dict(hello.get("models") or {})
                    self.state, self.error, self.online_since = "online", None, time.time()
                    self.key_rejected = False
                    self._logged_err = None
                online = True
                log.info("GPU worker connected: %s at %s, models %s", hello.get("gpu"), _host(url),
                         ", ".join(f"{k} {v}" for k, v in self.models.items()))
                self._receive(ws)
                return True, "the worker closed the connection"
        except Exception as e:
            if _key_refused(e):
                with self._lock:
                    if (url, token) == (self.url, self.token):
                        self.key_rejected = True
            return online, _describe(e)
        finally:
            with self._lock:
                if ws is not None and self._ws is ws:
                    self._ws = None
                if online:
                    self.online_since = None
                pending, self._pending = self._pending, {}
                self._ops = {}
            for fut in pending.values():
                if not fut.done():
                    fut.set_exception(WorkerUnavailable("connection to the GPU worker lost"))
            if ws is not None:
                _close_quietly(ws)

    def _receive(self, ws) -> None:
        for raw in ws:                        # ends when the connection closes
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            kind = msg.get("t")
            if kind == "res":
                with self._lock:
                    fut = self._pending.pop(msg.get("id"), None)
                    op = self._ops.pop(msg.get("id"), None)
                    # a frame checked for smoking is one "smoke" or one "smoke_det" request
                    meter = self._done.get(_CHECK_OF.get(op, op)) if msg.get("ok") else None
                    if meter is not None:
                        meter.add()
                if fut is not None and not fut.done():
                    fut.set_result(msg)
            elif kind == "load":
                with self._lock:
                    self._load = (time.monotonic(), msg)
            elif kind == "status":
                with self._lock:
                    self.models = dict(msg.get("models") or {})
                    self.hello.update({k: v for k, v in msg.items() if k not in ("t", "v", "gpu")})
                log.info("GPU worker models: %s", ", ".join(f"{k} {v}" for k, v in self.models.items()))


gpu = GpuWorkerClient()
