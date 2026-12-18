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

SightWatch checks every frame it can (protocol v2): each camera keeps several requests in flight.
A camera's vandalism frames arrive once each and stay here for its clips' 5 s span; clips from all
cameras that are waiting together run as one GPU batch. Smoking runs in two stages side by side, each
batching what all cameras sent meanwhile: the person detector on whole frames, then SigLIP on the
people's upper-body crops. JPEG decoding and resizing the crops run on other threads, so the GPU
does not wait for the CPU. Every answer says how long the request waited here ("q", ms), which tells
SightWatch to send less before a queue builds up.

Environment:
  SW_WORKER_TOKEN        access token (required)
  SW_WORKER_MODELS       models to load, default "vandal,smoke"
  SW_WORKER_BATCH        most vandalism clips per GPU batch, default 8 (1 = no batching)
  SW_WORKER_SMOKE_FRAMES most frames per person-detector batch, default 16
  SW_WORKER_SMOKE_CROPS  most people per SigLIP batch, default 32
"""
from __future__ import annotations

import asyncio
import functools
import hmac
import json
import logging
import os
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

from .protocol import PROTOCOL_VERSION, decode_jpeg, unpack_request

log = logging.getLogger("gpu_worker")

MODEL_NAMES = ("vandal", "smoke")
MAX_PENDING = 256         # requests in progress per connection
MAX_STREAMS = 32          # vandalism frame caches per connection (one per camera)
MAX_STREAM_FRAMES = 400   # frames one camera may keep here (~13 s at 30 fps, 150 KB each)
STREAM_IDLE_S = 120.0     # drop a camera's cache when it has sent nothing for this long
VANDAL_BATCH = max(1, int(os.environ.get("SW_WORKER_BATCH", "8") or 8))
SMOKE_FRAMES = max(1, int(os.environ.get("SW_WORKER_SMOKE_FRAMES", "16") or 16))
SMOKE_CROPS = max(1, int(os.environ.get("SW_WORKER_SMOKE_CROPS", "32") or 32))
LOAD_EVERY_S = 2.0        # how often SightWatch hears how busy the GPU is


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
                from vandalism_guard.engine import NUM_FRAMES, REMOTE_SIZE, VandalismModel

                m = VandalismModel.get()
                blank = np.zeros((REMOTE_SIZE, REMOTE_SIZE, 3), np.uint8)
                m.predict_many([[blank] * NUM_FRAMES])                              # warm-up
                m.predict_many([[blank] * NUM_FRAMES] * min(VANDAL_BATCH, 4))      # ... and a batch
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
                m.detect_many([np.zeros((360, 640, 3), np.uint8)] * 4)                 # ... batches
                m.score_prepared([m.prepare_crops([np.zeros((160, 120, 3), np.uint8)] * 8)])
                self.smoke = m
                self.extra["smoke"] = {"bundle": smoking.MODEL_DIR.name,
                                       "classifier": m.has_classifier, "thr": m.detect_threshold}
                self._set("smoke", "ready")
                log.info("smoking model ready on %s", m.device)
            except Exception as e:
                log.exception("smoking model failed to load")
                self._set("smoke", "error", f"{type(e).__name__}: {e}")


class Load:
    """How busy the worker is, sampled twice a second: the GPU's utilisation from the NVIDIA driver
    (NVML, as nvidia-smi shows it) and the share of time a model batch was running."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = 0
        self._since = 0.0
        self._acc = 0.0
        self._mark = time.monotonic()
        self._rows: deque = deque()            # (time, GPU % or None, busy share 0..1)
        self._nvml = None                      # NVML device handle; False: not available

    @contextmanager
    def running(self):
        """Around a model batch (any thread)."""
        with self._lock:
            if self._running == 0:
                self._since = time.monotonic()
            self._running += 1
        try:
            yield
        finally:
            with self._lock:
                self._running -= 1
                if self._running == 0:
                    self._acc += time.monotonic() - self._since

    def _gpu_percent(self) -> Optional[float]:
        if self._nvml is False or gpu_name() == "CPU":
            return None
        try:
            import pynvml

            if self._nvml is None:
                pynvml.nvmlInit()
                self._nvml = pynvml.nvmlDeviceGetHandleByIndex(0)
            return float(pynvml.nvmlDeviceGetUtilizationRates(self._nvml).gpu)
        except Exception:
            self._nvml = False                 # no NVML (pip package nvidia-ml-py): busy share only
            return None

    def sample(self) -> None:
        now = time.monotonic()
        with self._lock:
            acc = self._acc
            if self._running:
                acc += now - self._since
                self._since = now
            self._acc = 0.0
            span, self._mark = now - self._mark, now
        row = (now, self._gpu_percent(), min(1.0, acc / span) if span > 0 else 0.0)
        with self._lock:
            self._rows.append(row)
            while self._rows and now - self._rows[0][0] > 60:
                self._rows.popleft()

    def recent(self, span: float) -> Tuple[Optional[float], Optional[float]]:
        """(GPU %, busy share 0..1) over the last `span` seconds; None when unknown."""
        now = time.monotonic()
        with self._lock:
            rows = [r for r in self._rows if now - r[0] <= span]
        if not rows:
            return None, None
        gpu = [r[1] for r in rows if r[1] is not None]
        return (sum(gpu) / len(gpu) if gpu else None), sum(r[2] for r in rows) / len(rows)


class Stats:
    """Request counters for the launcher's once-a-minute status line."""

    def __init__(self) -> None:
        self.clients = 0
        self.errors = 0
        self._lock = threading.Lock()
        # (time, op, model ms, bytes received, batch size, ms waited here); op "expired" = dropped,
        # SightWatch had stopped waiting
        self._rows: deque = deque()

    def add(self, op: str, ms: float, nbytes: int, bs: int = 0, waited: float = 0.0) -> None:
        now = time.time()
        with self._lock:
            self._rows.append((now, op, ms, nbytes, bs, waited))
            while self._rows and now - self._rows[0][0] > 60:
                self._rows.popleft()

    def line(self) -> str:
        now = time.time()
        with self._lock:
            rows = [r for r in self._rows if now - r[0] <= 60]
        parts = [f"SightWatch connections {self.clients}"]
        for ops, label in ((("vandal",), "vandalism clips"), (("smoke", "smoke_det"), "smoking frames")):
            done = [r for r in rows if r[1] in ops]
            if done:
                bs = [r[4] for r in done if r[4]]
                parts.append(f"{label} {len(done) / 60:.1f}/s"
                             + (f" in batches of {sum(bs) / len(bs):.1f}" if bs else "")
                             + f", waiting {sum(r[5] for r in done) / len(done):.0f} ms")
        parts.append(f"in {sum(r[3] for r in rows) * 8 / 60 / 1e6:.1f} Mbit/s")
        util, busy = load.recent(60)
        if util is not None:
            parts.append(f"GPU busy {util:.0f}%")
        elif busy is not None:
            parts.append(f"models busy {busy * 100:.0f}% of the time")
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
        self.frames: Dict[str, Dict[int, np.ndarray]] = {}    # stream key -> frame seq -> RGB 224x224
        self.frames_used: Dict[str, float] = {}               # stream key -> last request (monotonic)
        self.frames_lock = threading.Lock()

    def post(self, payload: dict) -> None:
        self.out.put_nowait(json.dumps(payload, separators=(",", ":")))

    async def sender(self) -> None:
        while True:
            await self.ws.send_text(await self.out.get())


class VandalBatcher:
    """Runs the vandalism clips that are waiting together as one GPU batch (up to VANDAL_BATCH):
    with many cameras checking every frame, a batch keeps the GPU busier than one clip at a time."""

    def __init__(self) -> None:
        self._q: "queue.Queue" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def submit(self, frames: List[np.ndarray], header: dict, received: float) -> "asyncio.Future":
        fut = _loop.create_future()
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True, name="vandal-batch")
                self._thread.start()
        self._q.put((frames, header, received, fut))
        return fut

    @staticmethod
    def _resolve(fut: "asyncio.Future", value=None, error: Optional[BaseException] = None) -> None:
        def done() -> None:
            if fut.done():
                return
            if error is not None:
                fut.set_exception(error)
            else:
                fut.set_result(value)
        _loop.call_soon_threadsafe(done)

    def _run(self) -> None:
        while True:
            batch = [self._q.get()]
            while len(batch) < VANDAL_BATCH:
                try:
                    batch.append(self._q.get_nowait())
                except queue.Empty:
                    break
            live = []
            for item in batch:
                try:
                    _check_fresh(item[1], item[2])
                    live.append(item)
                except RequestError as e:
                    self._resolve(item[3], error=e)
            if not live:
                continue
            model = models.vandal
            t0 = time.perf_counter()
            try:
                if model is None:
                    raise RequestError(f"vandalism model is {models.state['vandal']}", "not_ready")
                with load.running():
                    ps = model.predict_many([item[0] for item in live])
            except Exception as e:
                if not isinstance(e, RequestError):
                    log.exception("vandalism batch failed")
                for item in live:
                    self._resolve(item[3], error=e)
                continue
            ms = round((time.perf_counter() - t0) * 1000, 1)
            now = time.monotonic()
            for item, p in zip(live, ps):
                waited = max(0.0, (now - item[2]) * 1000 - ms)
                self._resolve(item[3], {"p": round(p, 5), "ms": ms, "bs": len(live), "q": round(waited, 1)})


class _SmokeJob:
    """One smoking request on its way through SmokeBatcher's stages."""

    __slots__ = ("kind", "header", "received", "fut", "frame", "boxes", "pixels", "ms", "bs", "state")

    def __init__(self, kind: str, header: dict, received: float, fut: "asyncio.Future",
                 frame: Optional[np.ndarray] = None, pixels=None) -> None:
        self.kind = kind              # frame: score its people | det: people boxes only | crops: score them
        self.header, self.received, self.fut = header, received, fut
        self.frame, self.pixels = frame, pixels
        self.boxes: List[List[float]] = []
        self.ms = 0.0                 # model time: the batches it was in
        self.bs = 0                   # frames in its person-detector batch
        self.state = "queued"         # queued (in a stage) | passed (to the next stage) | done


class SmokeBatcher:
    """Smoking checks from all cameras in GPU batches, in two stages that run side by side:
        people  the person detector on up to SMOKE_FRAMES frames at once (frames of one size)
        crops   SigLIP + the classifier on up to SMOKE_CROPS upper-body crops at once
    While SigLIP works on one batch the detector works on the next, and the CPU work around them
    (decoding JPEGs, cutting and resizing the crops) runs on the executor's threads."""

    def __init__(self) -> None:
        self._people: "queue.Queue[_SmokeJob]" = queue.Queue()
        self._crops: "queue.Queue[_SmokeJob]" = queue.Queue()
        self._started = False
        self._lock = threading.Lock()

    def submit(self, kind: str, header: dict, received: float, frame: Optional[np.ndarray] = None,
               pixels=None) -> "asyncio.Future":
        with self._lock:
            if not self._started:
                self._started = True
                for target, name in ((self._run_people, "smoke-people"), (self._run_crops, "smoke-crops")):
                    threading.Thread(target=target, daemon=True, name=name).start()
        job = _SmokeJob(kind, header, received, _loop.create_future(), frame, pixels)
        (self._crops if kind == "crops" else self._people).put(job)
        return job.fut

    @staticmethod
    def _finish(job: _SmokeJob, payload: Optional[dict] = None,
                error: Optional[BaseException] = None) -> None:
        if error is None:
            waited = (time.monotonic() - job.received) * 1000 - job.ms
            payload.update(ms=round(job.ms, 1), q=round(max(0.0, waited), 1))
            if job.bs:
                payload["bs"] = job.bs
        job.frame = job.pixels = None
        job.state = "done"
        VandalBatcher._resolve(job.fut, payload, error)

    @staticmethod
    def _failed(jobs: List[_SmokeJob], e: Exception, what: str) -> None:
        """Fail the jobs still waiting in this stage (and log the error once)."""
        jobs = [job for job in jobs if job.state == "queued"]
        log.exception("smoking %s batch failed", what)
        stats.errors += len(jobs)
        err = RequestError(f"{type(e).__name__}: {e}", "failed")
        for job in jobs:
            SmokeBatcher._finish(job, error=err)

    @staticmethod
    def _admit(job: _SmokeJob, model) -> bool:
        try:
            _check_fresh(job.header, job.received)
            if model is None:
                raise RequestError(f"smoking model is {models.state['smoke']}", "not_ready")
            return True
        except RequestError as e:
            SmokeBatcher._finish(job, error=e)
            return False

    def _run_people(self) -> None:
        while True:
            jobs = [self._people.get()]
            while len(jobs) < SMOKE_FRAMES:
                try:
                    jobs.append(self._people.get_nowait())
                except queue.Empty:
                    break
            try:
                self._people_batch(jobs)
            except Exception as e:                 # keep the thread alive whatever happens
                self._failed(jobs, e, "person detector")

    def _people_batch(self, jobs: List[_SmokeJob]) -> None:
        from smoking_guard.engine import MIN_PERSON_H, upper_body

        model = models.smoke
        groups: Dict[tuple, List[_SmokeJob]] = {}
        for job in jobs:
            if self._admit(job, model):
                groups.setdefault(job.frame.shape, []).append(job)
        for group in groups.values():
            t0 = time.perf_counter()
            try:
                with load.running():
                    found = model.detect_many([job.frame for job in group])
            except Exception as e:
                self._failed(group, e, "person detector")
                continue
            ms = (time.perf_counter() - t0) * 1000
            for job, boxes in zip(group, found):
                job.ms += ms
                job.bs = len(group)
                if job.kind == "det":
                    self._finish(job, {"boxes": [[round(v, 2) for v in b] for b in boxes]})
                    continue
                job.boxes = [b[:4] for b in boxes if b[3] - b[1] >= MIN_PERSON_H]
                if not job.boxes:
                    self._finish(job, {"people": []})
                    continue
                try:
                    crops = [upper_body(job.frame, b) for b in job.boxes]
                except Exception as e:
                    self._failed([job], e, "crop")
                    continue
                job.frame = None
                job.state = "passed"
                _executor.submit(self._prepare, job, crops)

    def _prepare(self, job: _SmokeJob, crops: List[np.ndarray]) -> None:
        """Executor thread: resize a frame's crops for SigLIP, then queue them for the GPU."""
        try:
            job.pixels = models.smoke.prepare_crops(crops)
        except Exception as e:
            job.state = "queued"
            self._failed([job], e, "crop")
            return
        job.state = "queued"
        self._crops.put(job)

    def _run_crops(self) -> None:
        while True:
            jobs = [self._crops.get()]
            n = len(jobs[0].pixels)
            while n < SMOKE_CROPS:
                try:
                    job = self._crops.get_nowait()
                except queue.Empty:
                    break
                jobs.append(job)
                n += len(job.pixels)
            try:
                self._crops_batch(jobs)
            except Exception as e:                 # keep the thread alive whatever happens
                self._failed(jobs, e, "SigLIP")

    def _crops_batch(self, jobs: List[_SmokeJob]) -> None:
        model = models.smoke
        # a frame's crops were admitted with the frame: dropping them now would waste its detection
        live = [job for job in jobs if job.kind != "crops" or self._admit(job, model)]
        if not live:
            return
        t0 = time.perf_counter()
        with load.running():
            zs, clf = model.score_prepared([job.pixels for job in live], bs=SMOKE_CROPS)
        ms = (time.perf_counter() - t0) * 1000
        i = 0
        for job in live:
            k = len(job.pixels)
            z = [float(v) for v in zs[i:i + k]]
            c = None if clf is None else [float(v) for v in clf[i:i + k]]
            i += k
            job.ms += ms
            if job.kind == "crops":
                self._finish(job, {"zs": [round(v, 5) for v in z],
                                   "clf": None if c is None else [round(v, 5) for v in c]})
                continue
            people = []
            for b, zj, cj in zip(job.boxes, z, c if c is not None else [None] * k):
                people.append({"box": [float(v) for v in b], "zs": zj, "clf": cj,
                               "combo": zj if cj is None else (zj + cj) / 2})
            self._finish(job, {"people": people})


models = Models()
stats = Stats()
load = Load()
# JPEG decoding and resizing crops; the models run on the batchers' own threads
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="prep")
# Vandalism frames are stored in the order requests arrive, on one thread: a clip may use frames that
# an earlier request (still in flight) brought.
_ingest = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
_batcher = VandalBatcher()
_smoker = SmokeBatcher()
_clients: Set[Conn] = set()
_loop: Optional[asyncio.AbstractEventLoop] = None


def _hello() -> dict:
    return {"t": "hello", "v": PROTOCOL_VERSION, "gpu": gpu_name(), "batch": VANDAL_BATCH, **models.info()}


def _push_status() -> None:
    payload = {"t": "status", **models.info()}
    for conn in list(_clients):
        conn.post(payload)


async def _report_load() -> None:
    """Sample the load twice a second; tell SightWatch every LOAD_EVERY_S (shown next to the GPU's
    name, so an idle GPU is visible without opening Colab)."""
    ticks = 0
    while True:
        await asyncio.sleep(0.5)
        load.sample()
        ticks += 1
        if ticks % int(LOAD_EVERY_S / 0.5) or not _clients:
            continue
        util, busy = load.recent(LOAD_EVERY_S)
        payload = {"t": "load", "gpu": None if util is None else round(util),
                   "busy": None if busy is None else round(busy * 100)}
        for conn in list(_clients):
            conn.post(payload)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop
    _loop = asyncio.get_running_loop()
    gpu_name()                                  # import torch once, before the loader thread does
    models.listeners.append(lambda: _loop.call_soon_threadsafe(_push_status))
    models.start()
    reporter = asyncio.create_task(_report_load())
    try:
        yield
    finally:
        reporter.cancel()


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
            busy = conn.pending >= MAX_PENDING
            if busy and header.get("op") != "vandal":
                conn.post({"t": "res", "id": header.get("id"), "ok": False, "err": "worker busy",
                           "code": "busy"})
                continue
            # a vandalism request's frames are stored even when the worker is too busy to run its
            # clip: later clips of the camera use them
            conn.pending += 1
            task = asyncio.create_task(_serve(conn, header, blobs, len(data), time.monotonic(), busy))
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


async def _serve(conn: Conn, header: dict, blobs: list, nbytes: int, received: float,
                 busy: bool = False) -> None:
    rid, op = header.get("id"), header.get("op")
    try:
        if op == "vandal":
            frames = await _loop.run_in_executor(_ingest, _vandal_frames, conn, header, blobs)
            if busy:
                raise RequestError("worker busy", "busy")
            res = await _batcher.submit(frames, header, received)
        elif op in ("smoke", "smoke_det"):          # people in a whole frame / their boxes only
            frame = await _loop.run_in_executor(_executor, _smoke_frame, header, blobs, received)
            res = await _smoker.submit("frame" if op == "smoke" else "det", header, received, frame=frame)
        elif op == "smoke_crops":                   # people SightWatch cut from a 1080p+ frame
            pixels = await _loop.run_in_executor(_executor, _smoke_crops, header, blobs, received)
            res = await _smoker.submit("crops", header, received, pixels=pixels)
        elif op == "ping":
            res = {}
        else:
            raise RequestError(f"unknown request {op!r}", "bad_request")
        if op != "ping":
            stats.add(op, res.get("ms", 0.0), nbytes, res.get("bs", 0), res.get("q", 0.0))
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


def _vandal_frames(conn: Conn, header: dict, blobs: list) -> List[np.ndarray]:
    """Store a vandalism request's new frames in the camera's cache ("key") and return its clip's 16
    frames. Only frames the worker has not seen travel ("new" + blobs); the rest come from the cache,
    so a frame is sent once instead of once per clip it is in. Frames older than "keep_from" (the
    oldest one the camera can still use) are dropped."""
    from vandalism_guard.engine import NUM_FRAMES

    key = str(header.get("key", ""))[:128]
    try:
        seqs = [int(s) for s in header.get("seqs") or []]
        new = [int(s) for s in header.get("new") or []]
        keep_from = int(header.get("keep_from") or 0)
    except (TypeError, ValueError):
        raise RequestError("malformed vandalism request", "bad_request") from None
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
        for s in [s for s in cache if s < keep_from]:
            del cache[s]
        if len(cache) > MAX_STREAM_FRAMES:
            for s in sorted(cache)[:len(cache) - MAX_STREAM_FRAMES]:
                del cache[s]
        frames = [cache.get(s) for s in seqs]
    if any(f is None for f in frames):
        raise RequestError("frames missing; send them again", "missing")
    return frames


def _smoking_model():
    model = models.smoke
    if model is None:
        raise RequestError(f"smoking model is {models.state['smoke']}", "not_ready")
    return model


def _smoke_frame(header: dict, blobs: list, received: float) -> np.ndarray:
    """Executor thread: the frame of a "smoke" request (whole frame) or a "smoke_det" one (a frame
    SightWatch already shrank to the person detector's input size)."""
    _check_fresh(header, received)
    _smoking_model()
    if len(blobs) != 1:
        raise RequestError("malformed smoking request", "bad_request")
    return _decode(blobs[0])


def _smoke_crops(header: dict, blobs: list, received: float):
    """Executor thread: the people's upper-body crops, cut by SightWatch from the full-resolution
    frame, resized for SigLIP."""
    _check_fresh(header, received)
    model = _smoking_model()
    if not blobs:
        raise RequestError("malformed smoking request", "bad_request")
    return model.prepare_crops([cv2.cvtColor(_decode(b), cv2.COLOR_BGR2RGB) for b in blobs])
