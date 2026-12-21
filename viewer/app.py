import os
import re
import json
import time
import uuid
import signal
import asyncio
import logging
from pathlib import Path
from typing import List, Optional, Set
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from fall_guard.calibration import CubeCalibration, solve_cube_calibration
from gpu_worker.client import gpu
from gpu_worker.protocol import worker_ws_url
from labeler.router import router as label_router
from runtime_tuning import ai_threads, boost_current_thread, tune_interpreter
from .camera_manager import fleet
from .live import LiveClient, EventsClient, events, hub, json_default

load_dotenv()
log = logging.getLogger(__name__)
APP_VERSION = "2.0.0"


# Fast exit handler for immediate Ctrl+C termination on Windows
def fast_shutdown(signum=None, frame=None):
    try:
        fleet.shutdown()
    except Exception:
        pass
    os._exit(0)


try:
    signal.signal(signal.SIGINT, fast_shutdown)
    signal.signal(signal.SIGTERM, fast_shutdown)
except Exception:
    pass

VIEWER_DIR = Path(__file__).resolve().parent
ROOT_DIR = VIEWER_DIR.parent
STATIC_DIR = VIEWER_DIR / "static"          # classic UI (served at /classic)
FRONTEND_DIR = ROOT_DIR / "frontend"        # new UI (served at /)
OUTPUT_DIR = (ROOT_DIR / "output").resolve()
STATIC_DIR.mkdir(exist_ok=True)
UPLOAD_DIR = ROOT_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

# Classic UI alert sockets (/ws/alerts)
alert_subscribers: Set[WebSocket] = set()
loop: Optional[asyncio.AbstractEventLoop] = None


def broadcast_fall_alert_sync(alert_data: dict):
    """Bridge sync callback from CameraStream to the classic UI alert WebSockets."""
    if loop and loop.is_running() and alert_subscribers:
        msg = json.dumps(alert_data, default=str)
        for ws in list(alert_subscribers):
            asyncio.run_coroutine_threadsafe(ws.send_text(msg), loop)


def publish_alert(alert_data: dict):
    events.publish_threadsafe({"t": "alert", "alert": alert_data})


def publish_cameras():
    events.publish_threadsafe({"t": "cameras", "cameras": fleet.list_cameras(), "settings": fleet.grid_settings})


_proc = None


def _system_metrics() -> dict:
    global _proc
    try:
        import psutil
        if _proc is None:
            _proc = psutil.Process()
            _proc.cpu_percent(None)
            psutil.cpu_percent(None)
        return {
            "cpu": psutil.cpu_percent(None),
            "proc_cpu": round(_proc.cpu_percent(None) / (os.cpu_count() or 1), 1),
            "rss_mb": round(_proc.memory_info().rss / 2**20),
        }
    except Exception:
        return {}


async def _stats_loop():
    while True:
        await asyncio.sleep(1.0)
        if events.clients:
            try:
                events.broadcast({"t": "stats", "ts": time.time(), "cams": fleet.stats(),
                                  "sys": _system_metrics(), "gpu": gpu.status()}, droppable=True)
            except Exception:
                log.exception("stats broadcast failed")


def _loop_exception_handler(lp, context):
    # Windows' proactor loop logs a full traceback whenever a client drops its socket without a
    # clean close (tab killed, network lost). That is routine for a live viewer: don't log it.
    if isinstance(context.get("exception"), ConnectionResetError):
        return
    lp.default_exception_handler(context)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global loop
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(_loop_exception_handler)
    tune_interpreter()
    boost_current_thread()          # the event loop feeds every viewer: keep it ahead of AI work
    hub.attach_loop(loop)
    events.attach_loop(loop)
    fleet.add_alert_listener(broadcast_fall_alert_sync)
    fleet.add_alert_listener(publish_alert)
    fleet.add_change_listener(publish_cameras)
    stats_task = asyncio.create_task(_stats_loop())
    yield
    stats_task.cancel()
    fleet.shutdown()


app = FastAPI(title="SightWatch", version=APP_VERSION, lifespan=lifespan)

ALLOWED_SCHEMES = ("rtsp://", "rtsps://", "test:", "video:")


class CameraPayload(BaseModel):
    id: Optional[str] = None
    name: str
    url: str
    target_width: Optional[int] = None
    fall_guard_enabled: Optional[bool] = None
    vandalism_enabled: Optional[bool] = None
    smoking_enabled: Optional[bool] = None


class PlaybackPayload(BaseModel):
    action: str  # "toggle_pause" | "restart"


class SettingsPayload(BaseModel):
    grid_n: Optional[int] = None
    target_width: Optional[int] = None
    fall_guard_global: Optional[bool] = None


class FallGuardTogglePayload(BaseModel):
    enabled: bool


class GpuWorkerPayload(BaseModel):
    url: Optional[str] = None        # Server URL, may end in #key=<access key> as printed; "" clears it
    token: Optional[str] = None      # the access key on its own; omitted or "" keeps the saved one
    enabled: Optional[bool] = None   # "Use a GPU server" switch; on without a URL -> this PC until one is set
    fallback: Optional[bool] = None
    files_wait: Optional[bool] = None   # video files wait for the GPU server, so every frame is checked


class OrderPayload(BaseModel):
    ids: List[str]


class CalibrationPayload(BaseModel):
    enabled: bool = True
    corners_norm: List[List[float]]
    size_x: float = 2.0
    size_y: float = 2.0
    size_z: float = 2.0
    mode: str = "rigid"
    show_overlay: bool = True
    rigid: Optional[dict] = None


def _get_cam_or_404(cam_id: str):
    cam = fleet.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    return cam


# ============================================================ cameras
@app.get("/api/cameras")
def get_cameras():
    return {
        "cameras": fleet.list_cameras(),
        "settings": fleet.grid_settings,
        "recent_alerts": fleet.fall_alerts_history[-10:],
    }


@app.post("/api/cameras")
def save_camera(payload: CameraPayload):
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Camera name is required.")
    url_stripped = payload.url.strip().strip('"').strip("'")
    if not any(url_stripped.startswith(scheme) for scheme in ALLOWED_SCHEMES):
        # Allow local video file paths directly
        p = Path(url_stripped)
        if not p.is_absolute():
            p = ROOT_DIR / p
        if p.exists() and p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTS:
            url_stripped = f"video:{url_stripped}"
        else:
            raise HTTPException(
                status_code=400,
                detail="Invalid URL/source. Use 'rtsp://', 'rtsps://', 'test:', 'video:<path>', or upload a video file."
            )
    try:
        cam = fleet.add_camera(
            camera_id=payload.id,
            name=name,
            url=url_stripped,
            target_width=payload.target_width,
            fall_guard_enabled=payload.fall_guard_enabled,
            vandalism_enabled=payload.vandalism_enabled,
            smoking_enabled=payload.smoking_enabled,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "ok", "camera": cam.get_info()}


@app.post("/api/cameras/order")
def reorder_cameras(payload: OrderPayload):
    fleet.reorder(payload.ids)
    return {"status": "ok", "ids": list(fleet.cameras)}


@app.post("/api/upload_video")
async def upload_video(request: Request, filename: str = "test_video.mp4"):
    base_name = Path(filename).name
    ext = Path(base_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Supported: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}",
        )
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(base_name).stem)[:48] or "video"
    dest_name = f"{uuid.uuid4().hex[:8]}_{safe_stem}{ext}"
    dest_path = UPLOAD_DIR / dest_name

    total_bytes = 0
    with open(dest_path, "wb") as f:
        async for chunk in request.stream():
            total_bytes += len(chunk)
            f.write(chunk)

    if total_bytes == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return {
        "status": "ok",
        "url": f"video:uploads/{dest_name}",
        "filename": base_name,
        "bytes": total_bytes,
    }


@app.post("/api/cameras/{cam_id}/playback")
def control_playback(cam_id: str, payload: PlaybackPayload):
    cam = _get_cam_or_404(cam_id)
    if payload.action == "toggle_pause":
        paused = cam.toggle_pause()
        publish_cameras()
        return {"status": "ok", "paused": paused}
    if payload.action == "restart":
        cam.restart_video()
        publish_cameras()
        return {"status": "ok", "paused": False}
    raise HTTPException(status_code=400, detail="Unknown playback action")


@app.post("/api/cameras/{cam_id}/fall_guard")
def toggle_camera_fall_guard(cam_id: str, payload: FallGuardTogglePayload):
    _get_cam_or_404(cam_id)
    fleet.set_camera_fall_guard(cam_id, payload.enabled)
    return {"status": "ok", "camera_id": cam_id, "fall_guard_enabled": payload.enabled}


@app.post("/api/cameras/{cam_id}/vandalism")
def toggle_camera_vandalism(cam_id: str, payload: FallGuardTogglePayload):
    _get_cam_or_404(cam_id)
    fleet.set_camera_vandalism(cam_id, payload.enabled)
    return {"status": "ok", "camera_id": cam_id, "vandalism_enabled": payload.enabled}


@app.post("/api/cameras/{cam_id}/smoking")
def toggle_camera_smoking(cam_id: str, payload: FallGuardTogglePayload):
    _get_cam_or_404(cam_id)
    fleet.set_camera_smoking(cam_id, payload.enabled)
    return {"status": "ok", "camera_id": cam_id, "smoking_enabled": payload.enabled}


@app.post("/api/smoking/filter_alert")
async def smoking_filter_alert(request: Request, filename: Optional[str] = None, path: Optional[str] = None):
    """
    Smoking alert filter (zero-shot score >= the bundle's alert-filter threshold keeps the alert).
    Either POST the alert clip as the raw request body with ?filename=clip.mp4,
    or pass ?path=<local video path> for a file already on this machine.
    Returns {zs, combo, keep_alert, smoking, segments, timeline, ...}.
    """
    from smoking_guard.engine import score_clip

    tmp = None
    if path:
        p = Path(path.strip().strip('"'))
        if not p.is_absolute():
            p = ROOT_DIR / p
        if not p.is_file() or p.suffix.lower() not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"Video not found or unsupported: {path}")
        video = p
    else:
        ext = Path(filename or "alert.mp4").suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported video format '{ext}'")
        tmp = UPLOAD_DIR / f"alert_{uuid.uuid4().hex[:8]}{ext}"
        size = 0
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                f.write(chunk)
        if size == 0:
            tmp.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Empty upload. Send the clip as the request body or use ?path=")
        video = tmp
    try:
        result = await asyncio.get_running_loop().run_in_executor(None, score_clip, str(video))
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return {"status": "ok", "video": video.name, "decision": "KEEP" if result["keep_alert"] else "DROP", **result}


@app.post("/api/cameras/{cam_id}/calibration")
def save_camera_calibration(cam_id: str, payload: CalibrationPayload):
    cam = _get_cam_or_404(cam_id)
    if len(payload.corners_norm) != 8 or any(len(pt) != 2 for pt in payload.corners_norm):
        raise HTTPException(status_code=400, detail="corners_norm must contain 8 [x, y] points")

    cal_dict = payload.model_dump()
    cfg = CubeCalibration.from_dict(cal_dict)
    solved = solve_cube_calibration(cfg, 1280, 720)
    if solved is None:
        raise HTTPException(status_code=400, detail="Could not fit a valid 3D cube pose from these corners")

    fleet.set_camera_calibration(cam_id, cal_dict)
    snapped_norm = [[round(p[0] / 1280.0, 5), round(p[1] / 720.0, 5)] for p in solved.overlay_corners]
    return {
        "status": "ok",
        "calibration": cam.fall_guard.get_calibration_dict(),
        "reproj_err_px": round(solved.reproj_err, 2),
        "cam_height_m": round(float(solved.cam_pos_world[2]), 2),
        "snapped_corners_norm": snapped_norm,
    }


@app.post("/api/cameras/{cam_id}/calibration/snap")
def snap_camera_calibration(cam_id: str, payload: CalibrationPayload):
    _get_cam_or_404(cam_id)
    cfg = CubeCalibration.from_dict(payload.model_dump())
    solved = solve_cube_calibration(cfg, 1280, 720)
    if solved is None:
        raise HTTPException(status_code=400, detail="Degenerate cube corners")
    snapped_norm = [[round(p[0] / 1280.0, 5), round(p[1] / 720.0, 5)] for p in solved.overlay_corners]
    return {
        "status": "ok",
        "snapped_corners_norm": snapped_norm,
        "reproj_err_px": round(solved.reproj_err, 2),
        "cam_height_m": round(float(solved.cam_pos_world[2]), 2),
    }


@app.delete("/api/cameras/{cam_id}/calibration")
def delete_camera_calibration(cam_id: str):
    _get_cam_or_404(cam_id)
    fleet.set_camera_calibration(cam_id, None)
    return {"status": "ok", "camera_id": cam_id}


@app.delete("/api/cameras/{cam_id}")
def delete_camera(cam_id: str):
    fleet.remove_camera(cam_id)
    return {"status": "ok", "deleted": cam_id}


# ============================================================ settings, alerts, system
@app.get("/api/settings")
def get_settings():
    return fleet.grid_settings


@app.post("/api/settings")
def update_settings(payload: SettingsPayload):
    if payload.grid_n is not None:
        fleet.set_grid_dimension(payload.grid_n)
    if payload.target_width is not None:
        fleet.set_global_target_width(payload.target_width)
    if payload.fall_guard_global is not None:
        fleet.set_global_fall_guard(payload.fall_guard_global)
    return {"status": "ok", "settings": fleet.grid_settings}


@app.get("/api/gpu_worker")
def get_gpu_worker():
    """Remote GPU server (e.g. Google Colab) for vandalism + smoking. Never returns the access key."""
    return gpu.status()


@app.post("/api/gpu_worker")
def update_gpu_worker(payload: GpuWorkerPayload):
    """The Settings panel's GPU server switch and URL. Vandalism and smoking use the GPU server when
    the switch is on and a URL (with its key) is set; otherwise they run on this PC."""
    url = payload.url.strip() if payload.url is not None else None
    token = payload.token.strip() if payload.token else None
    if url:
        try:
            worker_ws_url(url)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    fleet.set_gpu_worker(url=url, token=token, enabled=payload.enabled, fallback=payload.fallback,
                         files_wait=payload.files_wait)
    status = gpu.status()
    events.publish_threadsafe({"t": "gpu", "gpu": status})
    return status


@app.get("/api/fall_alerts")
def get_fall_alerts():
    return {"alerts": fleet.fall_alerts_history}


@app.get("/api/alerts")
def get_alerts(limit: int = 200):
    return {"alerts": fleet.fall_alerts_history[-max(1, min(limit, 200)):]}


@app.delete("/api/alerts")
def clear_alerts():
    fleet.clear_alerts()
    events.publish_threadsafe({"t": "alerts_cleared"})
    return {"status": "ok"}


class AlertReview(BaseModel):
    verdict: Optional[str] = None      # "real" | "false" | None (clear)
    note: str = ""


@app.post("/api/alerts/{event_id}/review")
def review_alert(event_id: str, body: AlertReview):
    """Real / False alarm from the console. Smoking alerts also send the flagged person's crop to
    the Label studio project "Smoking alert review" (labeler/feedback.py)."""
    from labeler import feedback
    from labeler.store import LabelError

    alert = next((a for a in reversed(fleet.fall_alerts_history) if a.get("event_id") == event_id), None)
    if alert is None:
        raise HTTPException(404, "That alert is no longer in the list (the list is cleared on restart).")
    try:
        feedback.review(alert, body.verdict, body.note)
    except LabelError as e:
        raise HTTPException(e.status, str(e))
    events.publish_threadsafe({"t": "alert_update", "alert": alert})
    return {"status": "ok", "alert": alert}


@app.get("/api/alerts/review_stats")
def alert_review_stats():
    """Reviewed alerts so far: real / false alarm counts per kind and camera."""
    from labeler import feedback

    return feedback.stats()


@app.post("/api/test_alert")
def trigger_test_alert():
    cams = list(fleet.cameras.values())
    cam_name = cams[0].name if cams else "Camera 1"
    cam_id = cams[0].camera_id if cams else "cam_1"
    alert = {
        "camera_id": cam_id,
        "camera_name": cam_name,
        "event_id": f"test_{int(time.time() * 1000)}",
        "kind": "possible_fall",
        "severity": "warning",
        "track_id": 1,
        "ts": time.time(),
        "time_str": time.strftime("%H:%M:%S"),
        "test": True,
        "details": {
            "torso_angle": 74.5,
            "onset_drop": 0.42,
            "aspect": 1.45,
            "stay_down_s": 1.2,
        },
    }
    fleet.on_camera_fall_alert(alert)
    return {"status": "ok", "alert": alert}


def system_info() -> dict:
    from fall_guard.engine import get_best_model_path
    from smoking_guard import engine as smoking
    from vandalism_guard import engine as vandalism

    vdir = vandalism.find_model_dir()
    return {
        "version": APP_VERSION,
        "server_time": time.time(),
        "cpu_count": os.cpu_count(),
        "ai_threads": ai_threads(),
        "models": {
            "fall": {"name": Path(get_best_model_path()).name,
                     "engine": "OpenVINO" if "openvino" in get_best_model_path() else "PyTorch"},
            "vandalism": {"name": vdir.name if vdir else None, "available": vdir is not None,
                          "threshold": vandalism.DEFAULT_THRESHOLD},
            "smoking": {"name": smoking.MODEL_DIR.name, "detect": smoking.COMBO_DETECT,
                        "filter": smoking.ZS_FILTER},
        },
    }


@app.get("/api/system")
def get_system():
    return {**system_info(), "metrics": _system_metrics(), "cameras": fleet.stats()}


@app.get("/media/{path:path}")
def media(path: str):
    """Alert snapshots / clips under output/ (paths as reported in alert details)."""
    rel = path.replace("\\", "/").lstrip("/")
    p = (ROOT_DIR / rel).resolve()
    if not p.is_relative_to(OUTPUT_DIR) or not p.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(p, headers={"Cache-Control": "public, max-age=86400"})


# ============================================================ real-time sockets
@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket):
    """Video frames + AI overlay data for the cameras a browser tab is showing (new UI)."""
    await websocket.accept()
    client = LiveClient(websocket, fleet.get_camera)
    await client.run()


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    """Camera list changes, 1 Hz status, and alerts (new UI)."""
    await websocket.accept()
    client = EventsClient(websocket)
    client.put(json.dumps({
        "t": "hello",
        "cameras": fleet.list_cameras(),
        "settings": fleet.grid_settings,
        "alerts": fleet.fall_alerts_history[-100:],
        "stats": fleet.stats(),
        "system": system_info(),
        "gpu": gpu.status(),
    }, separators=(",", ":"), default=json_default))
    events.clients.add(client)
    try:
        await client.run()
    finally:
        events.clients.discard(client)


# Classic UI: MJPEG stream
@app.get("/api/stream/{cam_id}")
def stream_camera(cam_id: str):
    cam = _get_cam_or_404(cam_id)
    return StreamingResponse(
        cam.generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# Classic UI: per-camera binary WebSocket (frames with burned-in overlays)
@app.websocket("/ws/stream/{cam_id}")
async def websocket_stream(websocket: WebSocket, cam_id: str):
    cam = fleet.get_camera(cam_id)
    if not cam:
        await websocket.close(code=1008, reason="Camera not found")
        return

    await websocket.accept()
    wake = asyncio.Event()

    def on_notify(_cam: str, kind: str):
        if kind == "legacy":
            wake.set()

    hub.add_listener(cam_id, on_notify)
    cam.subscribe()
    last_seq = -1
    try:
        while True:
            wake.clear()
            frame_bytes, seq = cam.legacy_frame()
            if frame_bytes is not None and seq != last_seq:
                last_seq = seq
                await websocket.send_bytes(frame_bytes)
                continue
            try:
                await asyncio.wait_for(wake.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        hub.remove_listener(cam_id, on_notify)
        cam.unsubscribe()


# Classic UI: alert notifications
@app.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    await websocket.accept()
    alert_subscribers.add(websocket)
    try:
        while True:
            await asyncio.sleep(30)
            await websocket.send_text(json.dumps({"type": "ping"}))
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        alert_subscribers.discard(websocket)


# ============================================================ static UIs
class RevalidatingStaticFiles(StaticFiles):
    """Browsers revalidate (ETag) on every load: a new deploy is picked up without Ctrl+F5."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.include_router(label_router)
app.mount("/static", RevalidatingStaticFiles(directory=str(STATIC_DIR)), name="static")
if FRONTEND_DIR.is_dir():
    app.mount("/ui", RevalidatingStaticFiles(directory=str(FRONTEND_DIR)), name="ui")


@app.get("/")
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file, headers={"Cache-Control": "no-cache"})
    return serve_classic()


@app.get("/label")
def serve_label():
    """Labelling studio: trim videos, draw boxes, export training datasets."""
    page = FRONTEND_DIR / "label.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="Labelling studio not installed.")
    return FileResponse(page, headers={"Cache-Control": "no-cache"})


@app.get("/classic")
def serve_classic():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file, headers={"Cache-Control": "no-cache"})
    return JSONResponse({"message": "SightWatch running. No UI found."})


FAVICON_SVG = (b"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' "
               b"rx='8' fill='#2563eb'/><path d='M7 16s3.5-6 9-6 9 6 9 6-3.5 6-9 6-9-6-9-6z' fill='none' "
               b"stroke='white' stroke-width='2'/><circle cx='16' cy='16' r='2.6' fill='white'/></svg>")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Same eye icon as the new UI; pages without a <link rel=icon> (the classic UI) ask for this."""
    return Response(FAVICON_SVG, media_type="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


def run_server(host="0.0.0.0", port=8000):
    import uvicorn
    uvicorn.run("viewer.app:app", host=host, port=port, reload=False, ws_max_size=1 << 20)


if __name__ == "__main__":
    run_server()
