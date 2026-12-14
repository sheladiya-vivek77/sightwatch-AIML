import os
import re
import json
import uuid
import signal
import asyncio
from pathlib import Path
from typing import List, Optional, Set
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from fall_guard.calibration import CubeCalibration, solve_cube_calibration
from .camera_manager import fleet, mask_url_credentials

load_dotenv()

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
STATIC_DIR = VIEWER_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
UPLOAD_DIR = ROOT_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

# Active alert WebSocket connections
alert_subscribers: Set[WebSocket] = set()
loop: Optional[asyncio.AbstractEventLoop] = None


def broadcast_fall_alert_sync(alert_data: dict):
    """Bridge sync callback from CameraStream to async WebSockets."""
    global loop
    if loop and loop.is_running() and alert_subscribers:
        msg = json.dumps(alert_data)
        for ws in list(alert_subscribers):
            asyncio.run_coroutine_threadsafe(ws.send_text(msg), loop)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global loop
    loop = asyncio.get_running_loop()
    # Connect alert callback to broadcast hub
    fleet.add_alert_listener(broadcast_fall_alert_sync)
    yield
    fleet.shutdown()


app = FastAPI(title="SightWatch - RTSP Grid with Fall Guard AI", lifespan=lifespan)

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


class CalibrationPayload(BaseModel):
    enabled: bool = True
    corners_norm: List[List[float]]
    size_x: float = 2.0
    size_y: float = 2.0
    size_z: float = 2.0
    mode: str = "rigid"
    show_overlay: bool = True
    rigid: Optional[dict] = None


@app.get("/api/cameras")
def get_cameras():
    return {
        "cameras": fleet.list_cameras(),
        "settings": fleet.grid_settings,
        "recent_alerts": fleet.fall_alerts_history[-10:],
    }


@app.post("/api/cameras")
def save_camera(payload: CameraPayload):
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

    cam = fleet.add_camera(
        camera_id=payload.id,
        name=payload.name,
        url=url_stripped,
        target_width=payload.target_width,
        fall_guard_enabled=payload.fall_guard_enabled,
        vandalism_enabled=payload.vandalism_enabled,
        smoking_enabled=payload.smoking_enabled,
    )
    return {"status": "ok", "camera": cam.get_info()}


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
    cam = fleet.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if payload.action == "toggle_pause":
        paused = cam.toggle_pause()
        return {"status": "ok", "paused": paused}
    if payload.action == "restart":
        cam.restart_video()
        return {"status": "ok", "paused": False}
    raise HTTPException(status_code=400, detail="Unknown playback action")


@app.post("/api/cameras/{cam_id}/fall_guard")
def toggle_camera_fall_guard(cam_id: str, payload: FallGuardTogglePayload):
    cam = fleet.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    fleet.set_camera_fall_guard(cam_id, payload.enabled)
    return {"status": "ok", "camera_id": cam_id, "fall_guard_enabled": payload.enabled}


@app.post("/api/cameras/{cam_id}/vandalism")
def toggle_camera_vandalism(cam_id: str, payload: FallGuardTogglePayload):
    cam = fleet.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    fleet.set_camera_vandalism(cam_id, payload.enabled)
    return {"status": "ok", "camera_id": cam_id, "vandalism_enabled": payload.enabled}


@app.post("/api/cameras/{cam_id}/smoking")
def toggle_camera_smoking(cam_id: str, payload: FallGuardTogglePayload):
    cam = fleet.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    fleet.set_camera_smoking(cam_id, payload.enabled)
    return {"status": "ok", "camera_id": cam_id, "smoking_enabled": payload.enabled}


@app.post("/api/smoking/filter_alert")
async def smoking_filter_alert(request: Request, filename: Optional[str] = None, path: Optional[str] = None):
    """
    Smoking alert filter (report: zero-shot >= 0.85 keeps ~91% of real alerts, removes ~51% of false ones).
    Either POST the alert clip as the raw request body with ?filename=clip.mp4,
    or pass ?path=<local video path> for a file already on this machine.
    Returns {zs, combo, keep_alert, smoking, ...}.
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
    cam = fleet.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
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
    cam = fleet.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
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
    cam = fleet.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    fleet.set_camera_calibration(cam_id, None)
    return {"status": "ok", "camera_id": cam_id}


@app.delete("/api/cameras/{cam_id}")
def delete_camera(cam_id: str):
    fleet.remove_camera(cam_id)
    return {"status": "ok", "deleted": cam_id}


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


@app.get("/api/fall_alerts")
def get_fall_alerts():
    return {"alerts": fleet.fall_alerts_history}


@app.post("/api/test_alert")
def trigger_test_alert():
    import time
    cams = list(fleet.cameras.values())
    cam_name = cams[0].name if cams else "Camera 1"
    cam_id = cams[0].camera_id if cams else "cam_1"
    alert = {
        "camera_id": cam_id,
        "camera_name": cam_name,
        "event_id": f"test_{int(time.time())}",
        "kind": "possible_fall",
        "severity": "warning",
        "track_id": 1,
        "ts": time.time(),
        "time_str": time.strftime("%H:%M:%S"),
        "details": {
            "torso_angle": 74.5,
            "onset_drop": 0.42,
            "aspect": 1.45,
            "stay_down_s": 1.2,
        },
    }
    fleet.on_camera_fall_alert(alert)
    return {"status": "ok", "alert": alert}


# Standard MJPEG stream
@app.get("/api/stream/{cam_id}")
def stream_camera(cam_id: str):
    cam = fleet.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    return StreamingResponse(
        cam.generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# Binary WebSocket video stream
@app.websocket("/ws/stream/{cam_id}")
async def websocket_stream(websocket: WebSocket, cam_id: str):
    cam = fleet.get_camera(cam_id)
    if not cam:
        await websocket.close(code=1008, reason="Camera not found")
        return

    await websocket.accept()
    cam.subscribe()
    last_seq = -1

    current_loop = asyncio.get_running_loop()

    try:
        while True:
            frame_bytes, seq = await current_loop.run_in_executor(
                None, cam.wait_for_next_frame, last_seq, 0.5
            )

            if frame_bytes is not None and seq != last_seq:
                last_seq = seq
                await websocket.send_bytes(frame_bytes)
            else:
                await asyncio.sleep(0.01)

    except (WebSocketDisconnect, Exception):
        pass
    finally:
        cam.unsubscribe()


# WebSocket for real-time Fall Alert notifications
@app.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    await websocket.accept()
    alert_subscribers.add(websocket)
    try:
        while True:
            # Keep-alive ping
            await asyncio.sleep(30)
            await websocket.send_text(json.dumps({"type": "ping"}))
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        alert_subscribers.discard(websocket)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "SightWatch Viewer running. Static index.html not found."}


def run_server(host="0.0.0.0", port=8000):
    import uvicorn
    uvicorn.run("viewer.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run_server()
