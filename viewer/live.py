"""
Real-time fan-out from camera threads to browser WebSockets.

/ws/live    (one per browser tab, used by the video Web Worker)
    client -> server  {"op": "sub", "cams": {"<cam_id>": <width>, ...}}   full desired set
                      {"op": "ack", "cam": "<cam_id>"}                   one per received frame
    server -> client  binary video frames (see camera_manager.build_packet)
                      text {"t": "ov", "cam": ..., "fall"|"vandal"|"smoke": ...}  AI overlay data

    Flow control: at most WINDOW frames per camera are in flight; the next frame is the
    newest one available when the browser acks. A slow client therefore gets fewer frames
    instead of a growing delay, and never slows down other clients or the camera.

/ws/events  (one per browser tab, used by the UI thread)
    server -> client  {"t": "hello"|"cameras"|"stats"|"alert"|"alerts_cleared", ...}
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from typing import Any, Callable, Dict, Optional, Set

from fastapi import WebSocket

log = logging.getLogger(__name__)

WIDTH_LADDER = (320, 480, 640, 800, 960, 1280, 1600, 1920, 2560, 3840)
MAX_SUBSCRIPTIONS = 64


def json_default(o: Any) -> Any:
    """json.dumps fallback: numpy scalars/arrays (model outputs) -> plain Python values."""
    item = getattr(o, "item", None)
    if callable(item) and getattr(o, "ndim", 1) == 0:
        return item()
    tolist = getattr(o, "tolist", None)
    if callable(tolist):
        return tolist()
    return str(o)


def snap_width(width: Any) -> int:
    """Round a requested width up to the next ladder step (bounded number of encoder profiles)."""
    try:
        w = int(width)
    except (TypeError, ValueError):
        w = 640
    for step in WIDTH_LADDER:
        if step >= w:
            return step
    return WIDTH_LADDER[-1]


class LiveHub:
    """Thread-safe notification bridge: camera threads -> asyncio listeners, keyed by camera."""

    def __init__(self) -> None:
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._listeners: Dict[str, Set[Callable[[str, str], None]]] = defaultdict(set)

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def has_listeners(self, cam_id: str) -> bool:
        return bool(self._listeners.get(cam_id))

    def notify(self, cam_id: str, kind: str) -> None:
        """Called from any thread. kind: 'frame' | 'overlay' | 'legacy'."""
        loop = self.loop
        if loop is None or not self._listeners.get(cam_id):
            return
        try:
            loop.call_soon_threadsafe(self._dispatch, cam_id, kind)
        except RuntimeError:  # loop closed during shutdown
            pass

    def _dispatch(self, cam_id: str, kind: str) -> None:
        for cb in tuple(self._listeners.get(cam_id, ())):
            try:
                cb(cam_id, kind)
            except Exception:
                log.exception("live listener failed")

    def add_listener(self, cam_id: str, cb: Callable[[str, str], None]) -> None:
        self._listeners[cam_id].add(cb)

    def remove_listener(self, cam_id: str, cb: Callable[[str, str], None]) -> None:
        subs = self._listeners.get(cam_id)
        if subs is not None:
            subs.discard(cb)
            if not subs:
                self._listeners.pop(cam_id, None)


hub = LiveHub()


class LiveClient:
    """One /ws/live connection: camera subscriptions + per-camera flow control."""

    WINDOW = 2
    ACK_TIMEOUT_S = 3.0

    def __init__(self, ws: WebSocket, get_camera: Callable[[str], Any]):
        self.ws = ws
        self.get_camera = get_camera
        self.subs: Dict[str, int] = {}
        self.inflight: Dict[str, int] = {}
        self.sent_seq: Dict[str, int] = {}
        self.last_send: Dict[str, float] = {}
        self.dirty: Set[str] = set()
        self.dirty_overlay: Set[str] = set()
        self.wake = asyncio.Event()

    # ---- hub callback (runs in the event loop) ----
    def _on_notify(self, cam_id: str, kind: str) -> None:
        if kind == "frame":
            self.dirty.add(cam_id)
        elif kind == "overlay":
            self.dirty_overlay.add(cam_id)
        else:
            return
        self.wake.set()

    # ---- subscriptions ----
    def set_subscriptions(self, wanted_raw: Any) -> None:
        wanted: Dict[str, int] = {}
        if isinstance(wanted_raw, dict):
            for cam_id, width in list(wanted_raw.items())[:MAX_SUBSCRIPTIONS]:
                if isinstance(cam_id, str) and self.get_camera(cam_id) is not None:
                    wanted[cam_id] = snap_width(width)

        for cam_id, width in list(self.subs.items()):
            if wanted.get(cam_id) == width:
                continue
            cam = self.get_camera(cam_id)
            if cam is not None:
                cam.remove_profile(width)
            del self.subs[cam_id]
            if cam_id not in wanted:
                hub.remove_listener(cam_id, self._on_notify)
                for d in (self.inflight, self.sent_seq, self.last_send):
                    d.pop(cam_id, None)
                self.dirty.discard(cam_id)
                self.dirty_overlay.discard(cam_id)

        for cam_id, width in wanted.items():
            if self.subs.get(cam_id) == width:
                continue
            cam = self.get_camera(cam_id)
            if cam is None:
                continue
            hub.add_listener(cam_id, self._on_notify)
            cam.add_profile(width)
            self.subs[cam_id] = width
            self.inflight[cam_id] = 0
            self.sent_seq.pop(cam_id, None)
            self.dirty.add(cam_id)
            self.dirty_overlay.add(cam_id)
        self.wake.set()

    def close(self) -> None:
        for cam_id, width in self.subs.items():
            hub.remove_listener(cam_id, self._on_notify)
            cam = self.get_camera(cam_id)
            if cam is not None:
                cam.remove_profile(width)
        self.subs.clear()

    # ---- loops ----
    async def run(self) -> None:
        recv = asyncio.create_task(self._recv_loop())
        send = asyncio.create_task(self._send_loop())
        try:
            done, pending = await asyncio.wait({recv, send}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                exc = t.exception()
                if exc and not _is_disconnect(exc):
                    log.warning("live connection ended: %r", exc)
        finally:
            self.close()

    async def _recv_loop(self) -> None:
        while True:
            text = await self.ws.receive_text()
            try:
                msg = json.loads(text)
            except ValueError:
                continue
            op = msg.get("op") if isinstance(msg, dict) else None
            if op == "ack":
                cam_id = msg.get("cam")
                if cam_id in self.inflight:
                    self.inflight[cam_id] = max(0, self.inflight[cam_id] - 1)
                    self.dirty.add(cam_id)
                    self.wake.set()
            elif op == "sub":
                self.set_subscriptions(msg.get("cams"))

    async def _send_loop(self) -> None:
        ws = self.ws
        while True:
            await self.wake.wait()
            self.wake.clear()

            for cam_id in tuple(self.dirty_overlay):
                self.dirty_overlay.discard(cam_id)
                cam = self.get_camera(cam_id) if cam_id in self.subs else None
                text = cam.overlay_json if cam is not None else None
                if text:
                    await ws.send_text(text)

            now = time.monotonic()
            for cam_id in tuple(self.dirty):
                width = self.subs.get(cam_id)
                cam = self.get_camera(cam_id) if width is not None else None
                if cam is None:
                    self.dirty.discard(cam_id)
                    continue
                if self.inflight.get(cam_id, 0) >= self.WINDOW:
                    if now - self.last_send.get(cam_id, 0.0) < self.ACK_TIMEOUT_S:
                        continue  # stays dirty; the next ack wakes us
                    self.inflight[cam_id] = 0  # acks lost (e.g. throttled background tab): resync
                self.dirty.discard(cam_id)
                pkt = cam.latest_packet(width)
                if pkt is None or pkt.seq == self.sent_seq.get(cam_id):
                    continue
                await ws.send_bytes(pkt.data)
                self.sent_seq[cam_id] = pkt.seq
                self.inflight[cam_id] = self.inflight.get(cam_id, 0) + 1
                self.last_send[cam_id] = now


def _is_disconnect(exc: BaseException) -> bool:
    name = type(exc).__name__
    return name in ("WebSocketDisconnect", "ConnectionClosed", "ConnectionClosedOK",
                    "ConnectionClosedError", "ClientDisconnected", "CancelledError")


class EventsClient:
    """One /ws/events connection with its own bounded send queue (a slow tab never blocks others)."""

    MAX_QUEUE = 256

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.queue: asyncio.Queue = asyncio.Queue()

    def put(self, text: str, droppable: bool = False) -> None:
        if droppable and self.queue.qsize() > 8:
            return  # stats are periodic: skip when the client is behind
        if self.queue.qsize() >= self.MAX_QUEUE:
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.queue.put_nowait(text)

    async def run(self) -> None:
        async def sender():
            while True:
                await self.ws.send_text(await self.queue.get())

        async def receiver():
            while True:  # we only read to notice disconnects
                await self.ws.receive_text()

        tasks = {asyncio.create_task(sender()), asyncio.create_task(receiver())}
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()


class EventsHub:
    def __init__(self) -> None:
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.clients: Set[EventsClient] = set()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def broadcast(self, payload: Dict[str, Any], droppable: bool = False) -> None:
        """Event-loop thread only."""
        if not self.clients:
            return
        text = json.dumps(payload, separators=(",", ":"), default=json_default)
        for c in tuple(self.clients):
            c.put(text, droppable)

    def publish_threadsafe(self, payload: Dict[str, Any], droppable: bool = False) -> None:
        loop = self.loop
        if loop is None or not self.clients:
            return
        try:
            loop.call_soon_threadsafe(self.broadcast, payload, droppable)
        except RuntimeError:
            pass


events = EventsHub()
