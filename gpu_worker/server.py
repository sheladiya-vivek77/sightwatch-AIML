"""
SightWatch GPU worker: runs the heavy AI models for a SightWatch server that sends it frames.

  vandal   VideoMAE clip classifier          (vandalism_guard.engine.VandalismModel)
  smoke    YOLO11s people + SigLIP crops     (smoking_guard.engine.SmokingModel)

It uses SightWatch's own model classes, so a score here is the score SightWatch would compute on its
CPU (apart from JPEG transport and fp16 on the GPU). Fall detection stays on the SightWatch PC.

Start it with `python -m gpu_worker.run` (which also opens the tunnel), or directly:
    SW_WORKER_TOKEN=... uvicorn gpu_worker.server:app --host 127.0.0.1 --port 8700

Only JPEG frames reach the worker, never camera addresses or passwords. A WebSocket must present the
access token as `Authorization: Bearer <SW_WORKER_TOKEN>`; with no token set, every one is refused.

Environment:
  SW_WORKER_TOKEN    access token (required)
  SW_WORKER_MODELS   models to load, default "vandal,smoke"
"""
from __future__ import annotations

import asyncio
import functools
import hmac
import json
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

from .protocol import PROTOCOL_VERSION, decode_jpeg, unpack_request

log = logging.getLogger("gpu_worker")

MODEL_NAMES = ("vandal", "smoke")
MAX_PENDING = 64          # requests in progress per connection
MAX_STREAMS = 128         # vandalism frame caches per connection (one per camera, ~6 MB each)
STREAM_IDLE_S = 120.0     # drop a camera's cache when it has sent nothing for this long


class RequestError(Exception):
    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


def _decode(blob) -> np.ndarray:
    try:
        return decode_jpeg(blob)
    except ValueError as e:
        raise RequestError(str(e), "bad_request") from None


@functools.lru_cache(maxsize=1)
def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "CPU"


def gpu_memory() -> Optional[Tuple[float, float]]:
    """(used GB, total GB) on GPU 0, or None without a GPU."""
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            return (total - free) / 2**30, total / 2**30
    except Exception:
        pass
    return None


class Models:
    """Loads the models in a background thread. State per model: loading | ready | error | off."""

    def __init__(self) -> None:
        wanted = {m.strip() for m in os.environ.get("SW_WORKER_MODELS", "vandal,smoke").split(",")}
        self.state: Dict[str, str] = {m: "loading" if m in wanted else "off" for m in MODEL_NAMES}
        self.error: Dict[str, str] = {}
        self.extra: Dict[str, dict] = {}       # per-model details for SightWatch (bundle, classifier)
        self.vandal = None
        self.smoke = None
        self.listeners: List = []              # called (no args) whenever a state changes
        self._started = False
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        """Every wanted model has finished loading, successfully or not."""
        return all(s != "loading" for s in self.state.values())

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        threading.Thread(target=self._load_all, daemon=True, name="model-loader").start()

    def info(self) -> dict:
        return {"models": dict(self.state), "errors": dict(self.error), **self.extra}

    def _set(self, name: str, state: str, error: Optional[str] = None) -> None:
        self.state[name] = state
        if error:
            self.error[name] = error
        else:
            self.error.pop(name, None)
        for cb in list(self.listeners):
            try:
                cb()
            except Exception:
                log.exception("status listener failed")

    def _load_all(self) -> None:
        if self.state["vandal"] == "loading":
            try:
                from vandalism_guard.engine import NUM_FRAMES, PAD_SIZE, VandalismModel

                m = VandalismModel.get()
                m.predict([np.zeros((PAD_SIZE, PAD_SIZE, 3), np.uint8)] * NUM_FRAMES)  # warm-up
                self.vandal = m
                self.extra["vandal"] = {"model": m.model_dir.name}
                self._set("vandal", "ready")
                log.info("vandalism model ready on %s", m.device)
            except Exception as e:
                log.exception("vandalism model failed to load")
                self._set("vandal", "error", f"{type(e).__name__}: {e}")
        if self.state["smoke"] == "loading":
            try:
                from smoking_guard import engine as smoking

                m = smoking.SmokingModel.get()
                m.score_frame(np.zeros((720, 1280, 3), np.uint8))     # warm-up: person detector
                m.score_crops([np.zeros((160, 120, 3), np.uint8)])     # warm-up: SigLIP
                self.smoke = m
                self.extra["smoke"] = {"bundle": smoking.MODEL_DIR.name,
                                       "classifier": m.has_classifier, "thr": m.detect_threshold}
                self._set("smoke", "ready")
                log.info("smoking model ready on %s", m.device)
            except Exception as e:
                log.exception("smoking model failed to load")
                self._set("smoke", "error", f"{type(e).__name__}: {e}")


class Stats:
    """Request counters for the launcher's once-a-minute status line."""

    def __init__(self) -> None:
        self.clients = 0
        self.errors = 0
        self._lock = threading.Lock()
        # (time, op, model ms, bytes received); op "expired" = dropped, SightWatch had stopped waiting
        self._rows: deque = deque()

    def add(self, op: str, ms: float, nbytes: int) -> None:
        now = time.time()
        with self._lock:
            self._rows.append((now, op, ms, nbytes))
            while self._rows and now - self._rows[0][0] > 60:
                self._rows.popleft()

    def line(self) -> str:
        now = time.time()
        with self._lock:
            rows = [r for r in self._rows if now - r[0] <= 60]
        parts = [f"SightWatch connections {self.clients}"]
        for op, label in (("vandal", "vandalism"), ("smoke", "smoking")):
            ms = [r[2] for r in rows if r[1] == op]
            if ms:
                parts.append(f"{label} {len(ms)}/min at {sum(ms) / len(ms):.0f} ms")
        parts.append(f"in {sum(r[3] for r in rows) * 8 / 60 / 1e6:.1f} Mbit/s")
        mem = gpu_memory()
        if mem:
            parts.append(f"GPU memory {mem[0]:.1f}/{mem[1]:.0f} GB")
        late = sum(1 for r in rows if r[1] == "expired")
        if late:
            parts.append(f"{late} dropped as too late (worker overloaded?)")
        if self.errors:
            parts.append(f"errors {self.errors}")
        return time.strftime("%H:%M:%S  ") + " · ".join(parts)


class Conn:
    """One SightWatch connection: its outgoing queue and its cameras' vandalism frame caches."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.out: asyncio.Queue = asyncio.Queue()
        self.pending = 0
        self.tasks: Set[asyncio.Task] = set()
        self.frames: Dict[str, Dict[int, np.ndarray]] = {}    # stream key -> frame seq -> RGB
        self.frames_used: Dict[str, float] = {}               # stream key -> last request (monotonic)
        self.frames_lock = threading.Lock()

    def post(self, payload: dict) -> None:
        self.out.put_nowait(json.dumps(payload, separators=(",", ":")))

    async def sender(self) -> None:
        while True:
            await self.ws.send_text(await self.out.get())


models = Models()
stats = Stats()
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="infer")
_clients: Set[Conn] = set()
_loop: Optional[asyncio.AbstractEventLoop] = None


def _hello() -> dict:
    return {"t": "hello", "v": PROTOCOL_VERSION, "gpu": gpu_name(), **models.info()}


def _push_status() -> None:
    payload = {"t": "status", **models.info()}
    for conn in list(_clients):
        conn.post(payload)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop
    _loop = asyncio.get_running_loop()
    gpu_name()                                  # import torch once, before the loader thread does
    models.listeners.append(lambda: _loop.call_soon_threadsafe(_push_status))
    models.start()
    yield


app = FastAPI(title="SightWatch GPU worker", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/", response_class=PlainTextResponse)
def index() -> str:
    return ("SightWatch GPU server is running.\n"
            "In SightWatch: Settings > GPU server > switch on 'Use a GPU server' and paste the Server URL\n"
            "the notebook printed (it ends in #key=...).\n")


@app.get("/health")
def health() -> dict:
    return {"ok": True, "gpu": gpu_name(), "models": dict(models.state)}


def _authorized(header: str) -> bool:
    token = os.environ.get("SW_WORKER_TOKEN", "")
    scheme, _, value = (header or "").partition(" ")
    return (bool(token) and scheme.lower() == "bearer"
            and hmac.compare_digest(value.strip().encode(), token.encode()))


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    if not _authorized(ws.headers.get("authorization", "")):
        await ws.close(code=1008)               # before accept(): the client gets HTTP 403
        return
    await ws.accept()
    conn = Conn(ws)
    _clients.add(conn)
    stats.clients = len(_clients)
    log.info("SightWatch connected")
    conn.post(_hello())
    sender = asyncio.create_task(conn.sender())
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if not data:
                continue
            try:
                header, blobs = unpack_request(data)
            except ValueError as e:
                conn.post({"t": "res", "id": None, "ok": False, "err": str(e), "code": "bad_request"})
                continue
            if conn.pending >= MAX_PENDING:
                conn.post({"t": "res", "id": header.get("id"), "ok": False, "err": "worker busy",
                           "code": "busy"})
                continue
            conn.pending += 1
            task = asyncio.create_task(_serve(conn, header, blobs, len(data), time.monotonic()))
            conn.tasks.add(task)
            task.add_done_callback(conn.tasks.discard)
    except WebSocketDisconnect:
        pass
    finally:
        _clients.discard(conn)
        stats.clients = len(_clients)
        sender.cancel()
        for task in list(conn.tasks):
            task.cancel()
        log.info("SightWatch disconnected")


async def _serve(conn: Conn, header: dict, blobs: list, nbytes: int, received: float) -> None:
    rid, op = header.get("id"), header.get("op")
    try:
        if op == "vandal":
            res = await _loop.run_in_executor(_executor, _vandal, conn, header, blobs, received)
        elif op == "smoke":
            res = await _loop.run_in_executor(_executor, _smoke, header, blobs, received)
        elif op == "ping":
            res = {}
        else:
            raise RequestError(f"unknown request {op!r}", "bad_request")
        if op != "ping":
            stats.add(op, res.get("ms", 0.0), nbytes)
        reply = {"t": "res", "id": rid, "ok": True, **res}
    except RequestError as e:
        if e.code == "expired":
            stats.add("expired", 0.0, nbytes)
        reply = {"t": "res", "id": rid, "ok": False, "err": str(e), "code": e.code}
    except Exception as e:
        stats.errors += 1
        log.exception("%s request failed", op)
        reply = {"t": "res", "id": rid, "ok": False, "err": f"{type(e).__name__}: {e}", "code": "failed"}
    finally:
        conn.pending -= 1
    conn.post(reply)


def _check_fresh(header: dict, received: float) -> None:
    """Skip a request SightWatch has stopped waiting for. Its header carries "ttl", how long
    SightWatch waits for the answer; past that it has given up (and sent newer work), so running
    the model now would only make an overloaded worker fall further behind."""
    try:
        ttl = float(header.get("ttl") or 0)
    except (TypeError, ValueError):
        ttl = 0.0
    if ttl > 0 and time.monotonic() - received > ttl:
        raise RequestError("dropped: waited longer than SightWatch would wait for it", "expired")


def _vandal(conn: Conn, header: dict, blobs: list, received: float) -> dict:
    """One clip of NUM_FRAMES frames. Only frames the worker has not seen travel ("new" + blobs);
    the rest come from this connection's cache for the camera ("key"), so a frame is sent once
    instead of once per window it appears in."""
    from vandalism_guard.engine import NUM_FRAMES

    _check_fresh(header, received)
    model = models.vandal
    if model is None:
        raise RequestError(f"vandalism model is {models.state['vandal']}", "not_ready")
    key = str(header.get("key", ""))[:128]
    seqs = [int(s) for s in header.get("seqs") or []]
    new = [int(s) for s in header.get("new") or []]
    if len(new) != len(blobs) or len(seqs) != NUM_FRAMES:
        raise RequestError("malformed vandalism request", "bad_request")
    decoded = {s: cv2.cvtColor(_decode(b), cv2.COLOR_BGR2RGB) for s, b in zip(new, blobs)}
    now = time.monotonic()
    with conn.frames_lock:
        # cameras that were switched off or re-created stop sending: forget their frames
        for k in [k for k, t in conn.frames_used.items() if now - t > STREAM_IDLE_S and k != key]:
            conn.frames.pop(k, None)
            conn.frames_used.pop(k, None)
        cache = conn.frames.get(key)
        if cache is None:
            while len(conn.frames) >= MAX_STREAMS:
                oldest = min(conn.frames_used, key=conn.frames_used.get)
                conn.frames.pop(oldest, None)
                conn.frames_used.pop(oldest, None)
            cache = conn.frames[key] = {}
        conn.frames_used[key] = now
        cache.update(decoded)
        frames = [cache.get(s) for s in seqs]
        keep = set(seqs)
        for s in [s for s in cache if s not in keep]:
            del cache[s]
        if any(f is None for f in frames):
            del conn.frames[key]                 # start this camera over
            conn.frames_used.pop(key, None)
            raise RequestError("frames missing; send the whole clip", "missing")
    t0 = time.perf_counter()
    p = model.predict(frames)
    return {"p": round(p, 5), "ms": round((time.perf_counter() - t0) * 1000, 1)}


def _smoke(header: dict, blobs: list, received: float) -> dict:
    _check_fresh(header, received)
    model = models.smoke
    if model is None:
        raise RequestError(f"smoking model is {models.state['smoke']}", "not_ready")
    if len(blobs) != 1:
        raise RequestError("malformed smoking request", "bad_request")
    frame = _decode(blobs[0])
    t0 = time.perf_counter()
    people = model.score_frame(frame)
    return {"people": people, "ms": round((time.perf_counter() - t0) * 1000, 1)}
