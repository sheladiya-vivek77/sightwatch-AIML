"""HTTP API of the labelling studio (mounted at /api/label by viewer.app)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .export import FORMATS, jobs, list_exports
from .media import jpeg, readers
from .store import IMAGE_EXTS, UPLOAD_DIR, VIDEO_EXTS, LabelError, new_id, safe_name, store

router = APIRouter(prefix="/api/label", tags=["labelling"])
MAX_UPLOAD = 8 << 30


def _err(e: LabelError):
    raise HTTPException(status_code=e.status, detail=str(e))


class NewProject(BaseModel):
    name: str
    classes: List[str] = []


class ProjectPatch(BaseModel):
    name: Optional[str] = None
    classes: Optional[List[dict]] = None


class LinkUpload(BaseModel):
    file: str


class Segment(BaseModel):
    id: Optional[str] = None
    item: str
    start: float
    end: float
    cls: str


class Box(BaseModel):
    id: Optional[str] = None
    cls: str
    x: float
    y: float
    w: float
    h: float


class FrameAnn(BaseModel):
    item: str
    f: int = 0
    boxes: List[Box] = []
    tags: List[str] = []
    done: bool = False


class ExportOpts(BaseModel):
    name: Optional[str] = None
    val: float = Field(0.2, ge=0, le=0.5)
    frame_fps: float = Field(2.0, ge=0, le=30)
    crop_pad: float = Field(0.1, ge=0, le=1)
    formats: List[str] = list(FORMATS)


# ---------------------------------------------------------------------------- projects
@router.get("/projects")
def list_projects():
    return {"projects": store.list()}


@router.post("/projects")
def create_project(body: NewProject):
    try:
        return store.create(body.name, [c for c in body.classes if c.strip()]).snapshot()
    except LabelError as e:
        _err(e)


@router.get("/projects/{pid}")
def get_project(pid: str):
    try:
        return store.get(pid).snapshot()
    except LabelError as e:
        _err(e)


@router.patch("/projects/{pid}")
def patch_project(pid: str, body: ProjectPatch):
    try:
        p = store.get(pid)
        if body.name is not None:
            store.rename(pid, body.name)
        if body.classes is not None:
            p.set_classes(body.classes)
        return p.snapshot()
    except LabelError as e:
        _err(e)


@router.delete("/projects/{pid}")
def delete_project(pid: str):
    try:
        p = store.get(pid)
        for it in p.data["items"]:
            try:
                readers.drop(p.item_path(it))
            except LabelError:
                pass
        store.delete(pid)
        return {"status": "ok"}
    except LabelError as e:
        _err(e)


# ---------------------------------------------------------------------------- media
@router.get("/uploads")
def list_uploads():
    """Videos already uploaded to SightWatch (uploads/), so they can be labelled without re-uploading."""
    out = []
    if UPLOAD_DIR.is_dir():
        for f in UPLOAD_DIR.iterdir():
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS | IMAGE_EXTS:
                st = f.stat()
                out.append({"file": f.name, "name": re.sub(r"^[0-9a-f]{8}_", "", f.name),
                            "bytes": st.st_size, "mtime": st.st_mtime})
    return {"uploads": sorted(out, key=lambda u: -u["mtime"])}


@router.post("/projects/{pid}/items/link")
def link_upload(pid: str, body: LinkUpload):
    try:
        p = store.get(pid)
        path = (UPLOAD_DIR / Path(body.file).name).resolve()
        if not path.is_relative_to(UPLOAD_DIR) or not path.is_file():
            raise LabelError("That upload no longer exists.", 404)
        if any(it["src"] == f"uploads/{path.name}" for it in p.data["items"]):
            raise LabelError("That video is already in this project.", 409)
        return p.add_item(path, re.sub(r"^[0-9a-f]{8}_", "", path.name), f"uploads/{path.name}")
    except LabelError as e:
        _err(e)


@router.post("/projects/{pid}/items/upload")
async def upload_item(pid: str, request: Request, filename: str):
    try:
        p = store.get(pid)
    except LabelError as e:
        _err(e)
    base = Path(filename).name
    ext = Path(base).suffix.lower()
    if ext not in VIDEO_EXTS | IMAGE_EXTS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Videos: {', '.join(sorted(VIDEO_EXTS))}; "
                                 f"images: {', '.join(sorted(IMAGE_EXTS))}.")
    dest = p.dir / "media" / f"{new_id(8)}_{safe_name(Path(base).stem)}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_UPLOAD:
                    raise HTTPException(413, "File is larger than 8 GB.")
                f.write(chunk)
        if total == 0:
            raise HTTPException(400, "Uploaded file is empty.")
        return await run_in_threadpool(p.add_item, dest, base, f"media/{dest.name}")
    except LabelError as e:
        dest.unlink(missing_ok=True)
        _err(e)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


@router.delete("/projects/{pid}/items/{iid}")
def delete_item(pid: str, iid: str):
    try:
        p = store.get(pid)
        try:
            readers.drop(p.item_path(p.item(iid)))
        except LabelError:
            pass
        p.remove_item(iid)
        return {"status": "ok"}
    except LabelError as e:
        _err(e)


@router.get("/projects/{pid}/items/{iid}/media")
def item_media(pid: str, iid: str):
    """The original file (range requests, so the browser can seek)."""
    try:
        p = store.get(pid)
        return FileResponse(p.item_path(p.item(iid)), headers={"Cache-Control": "private, max-age=3600"})
    except LabelError as e:
        _err(e)


@router.get("/projects/{pid}/items/{iid}/frame")
def item_frame(pid: str, iid: str, f: int = 0, w: int = 0):
    """One exact frame as JPEG: what boxes are drawn on, and what the export writes."""
    try:
        p = store.get(pid)
        it = p.item(iid)
        img = readers.frame(p.item_path(it), max(0, f), it["kind"])
        return Response(jpeg(img, 90, w or None), media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=600"})
    except LabelError as e:
        _err(e)


# ---------------------------------------------------------------------------- annotations
@router.put("/projects/{pid}/segments")
def put_segment(pid: str, body: Segment):
    try:
        return store.get(pid).put_segment(body.model_dump())
    except LabelError as e:
        _err(e)


@router.delete("/projects/{pid}/segments/{sid}")
def delete_segment(pid: str, sid: str):
    try:
        store.get(pid).delete_segment(sid)
        return {"status": "ok"}
    except LabelError as e:
        _err(e)


@router.put("/projects/{pid}/frames")
def put_frame(pid: str, body: FrameAnn):
    try:
        return {"frame": store.get(pid).put_frame(body.model_dump())}
    except LabelError as e:
        _err(e)


# ---------------------------------------------------------------------------- export
@router.post("/projects/{pid}/export")
def start_export(pid: str, body: ExportOpts):
    try:
        bad = [f for f in body.formats if f not in FORMATS]
        if bad or not body.formats:
            raise LabelError(f"Pick at least one of: {', '.join(FORMATS)}.")
        return jobs.start(store.get(pid), body.model_dump())
    except LabelError as e:
        _err(e)


@router.get("/projects/{pid}/export")
def export_status(pid: str):
    try:
        p = store.get(pid)
        return {"job": jobs.status(pid), "exports": list_exports(p)}
    except LabelError as e:
        _err(e)


@router.post("/projects/{pid}/export/cancel")
def cancel_export(pid: str):
    jobs.cancel(pid)
    return {"status": "ok"}


def _export_path(pid: str, name: str) -> Path:
    p = store.get(pid)
    d = (p.dir / "exports").resolve()
    f = (d / Path(name).name).resolve()
    if f.parent != d or f.suffix != ".zip" or not f.is_file():
        raise LabelError("That export no longer exists.", 404)
    return f


@router.get("/projects/{pid}/exports/{name}")
def download_export(pid: str, name: str):
    try:
        f = _export_path(pid, name)
        return FileResponse(f, media_type="application/zip", filename=f.name)
    except LabelError as e:
        _err(e)


@router.delete("/projects/{pid}/exports/{name}")
def delete_export(pid: str, name: str):
    try:
        _export_path(pid, name).unlink()
        return {"status": "ok"}
    except LabelError as e:
        _err(e)


@router.get("/notebook")
def training_notebook():
    nb = Path(__file__).resolve().parent / "SightWatch_Train.ipynb"
    if not nb.is_file():
        return JSONResponse({"detail": "Notebook missing."}, status_code=404)
    return FileResponse(nb, media_type="application/x-ipynb+json", filename=nb.name)
