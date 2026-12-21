"""Labelling projects on disk: datasets/<project id>/project.json plus the media added to it.

project.json (version 1):
  classes   [{id, name, color}]                         order = class index in exports
  items     [{id, kind: video|image, name, src, w, h, fps, frames, duration, added}]
            src is "media/<file>" (inside the project) or "uploads/<file>" (the app's uploads)
  segments  [{id, item, start, end, cls}]               seconds, start < end
  frames    [{item, f, boxes: [{id, cls, x, y, w, h}], tags: [cls], done}]
            boxes are 0..1 fractions of the frame (x, y = top-left). done = reviewed: a done frame
            with no boxes is a negative example (nothing to find in it).
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("SIGHTWATCH_DATASETS") or (ROOT_DIR / "datasets")).resolve()
UPLOAD_DIR = (ROOT_DIR / "uploads").resolve()

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PALETTE = ["#ef4444", "#3b82f6", "#22c55e", "#f59e0b", "#a855f7", "#06b6d4",
           "#ec4899", "#84cc16", "#f97316", "#14b8a6", "#6366f1", "#eab308"]
_PID = re.compile(r"^[a-f0-9]{8,32}$")
_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


class LabelError(ValueError):
    """A request that can't be applied; the message is shown to the user."""

    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def new_id(n: int = 8) -> str:
    return uuid.uuid4().hex[:n]


def safe_name(s: str, n: int = 48) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("._")[:n] or "file"


def _now() -> float:
    return round(time.time(), 3)


class Project:
    def __init__(self, pid: str, data: dict):
        self.id = pid
        self.dir = DATA_DIR / pid
        self.data = data
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ persistence
    def save(self) -> None:
        self.data["updated"] = _now()
        tmp = self.dir / "project.json.tmp"
        tmp.write_text(json.dumps(self.data, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.dir / "project.json")

    def snapshot(self) -> dict:
        with self.lock:
            return copy.deepcopy(self.data)

    def summary(self) -> dict:
        with self.lock:
            d = self.data
            return {"id": self.id, "name": d["name"], "created": d["created"], "updated": d.get("updated"),
                    "classes": len(d["classes"]), "items": len(d["items"]),
                    "segments": len(d["segments"]),
                    "boxes": sum(len(f["boxes"]) for f in d["frames"]),
                    "frames": len(d["frames"])}

    # ------------------------------------------------------------------ lookups
    def item(self, iid: str) -> dict:
        for it in self.data["items"]:
            if it["id"] == iid:
                return it
        raise LabelError("That video or image is not in this project.", 404)

    def item_path(self, it: dict) -> Path:
        src = it["src"]
        base = self.dir if src.startswith("media/") else ROOT_DIR
        p = (base / src).resolve()
        allowed = (self.dir / "media").resolve() if src.startswith("media/") else UPLOAD_DIR
        if not p.is_relative_to(allowed):
            raise LabelError("Bad media path.", 400)
        if not p.is_file():
            raise LabelError(f"The file for '{it['name']}' is missing on disk.", 404)
        return p

    def _class_ids(self) -> set:
        return {c["id"] for c in self.data["classes"]}

    def _check_cls(self, cid: str) -> None:
        if cid not in self._class_ids():
            raise LabelError("Unknown label. Add it to the project's labels first.")

    # ------------------------------------------------------------------ classes
    def set_classes(self, classes: List[dict]) -> dict:
        """Replace the label list. Labels keep their ids, so renaming keeps annotations;
        annotations of removed labels are deleted (the UI confirms that first)."""
        with self.lock:
            out, names = [], set()
            for i, c in enumerate(classes):
                name = re.sub(r"\s+", " ", str(c.get("name", ""))).strip()[:40]
                if not name:
                    raise LabelError("A label needs a name.")
                if name.lower() in names:
                    raise LabelError(f"Two labels are called '{name}'.")
                names.add(name.lower())
                color = c.get("color") if _COLOR.match(str(c.get("color", ""))) else PALETTE[i % len(PALETTE)]
                out.append({"id": c.get("id") or new_id(6), "name": name, "color": color})
            keep = {c["id"] for c in out}
            d = self.data
            d["classes"] = out
            d["segments"] = [s for s in d["segments"] if s["cls"] in keep]
            for f in d["frames"]:
                f["boxes"] = [b for b in f["boxes"] if b["cls"] in keep]
                f["tags"] = [t for t in f["tags"] if t in keep]
            d["frames"] = [f for f in d["frames"] if f["boxes"] or f["tags"] or f.get("done")]
            self.save()
            return self.snapshot()

    # ------------------------------------------------------------------ items
    def add_item(self, path: Path, name: str, src: str) -> dict:
        from .media import probe

        meta = probe(path)
        it = {"id": new_id(8), "name": name[:120], "src": src, "added": _now(), **meta}
        with self.lock:
            self.data["items"].append(it)
            self.save()
        return it

    def remove_item(self, iid: str) -> None:
        with self.lock:
            it = self.item(iid)
            d = self.data
            d["items"] = [x for x in d["items"] if x["id"] != iid]
            d["segments"] = [s for s in d["segments"] if s["item"] != iid]
            d["frames"] = [f for f in d["frames"] if f["item"] != iid]
            self.save()
        if it["src"].startswith("media/"):        # only files this project owns; never uploads/
            try:
                self.item_path(it).unlink()
            except Exception:
                pass

    # ------------------------------------------------------------------ segments
    def put_segment(self, seg: dict) -> dict:
        with self.lock:
            it = self.item(seg["item"])
            if it["kind"] != "video":
                raise LabelError("Only videos can be trimmed into clips.")
            self._check_cls(seg["cls"])
            dur = float(it.get("duration") or 0) or 1e9
            start = max(0.0, min(float(seg["start"]), dur))
            end = max(0.0, min(float(seg["end"]), dur))
            if end - start < 0.1:
                raise LabelError("A clip must be at least 0.1 s long: set its end after its start.")
            sid = seg.get("id") or new_id(8)
            row = {"id": sid, "item": it["id"], "start": round(start, 3), "end": round(end, 3), "cls": seg["cls"]}
            segs = self.data["segments"]
            for i, s in enumerate(segs):
                if s["id"] == sid:
                    segs[i] = row
                    break
            else:
                segs.append(row)
            self.save()
            return row

    def delete_segment(self, sid: str) -> None:
        with self.lock:
            n = len(self.data["segments"])
            self.data["segments"] = [s for s in self.data["segments"] if s["id"] != sid]
            if len(self.data["segments"]) == n:
                raise LabelError("That clip no longer exists.", 404)
            self.save()

    # ------------------------------------------------------------------ frame annotations
    def put_frame(self, fr: dict) -> Optional[dict]:
        """Upsert one frame's boxes and whole-frame labels; returns None when it became empty."""
        with self.lock:
            it = self.item(fr["item"])
            f = 0 if it["kind"] == "image" else int(fr["f"])
            if f < 0 or (it.get("frames") and f >= it["frames"]):
                raise LabelError("That frame is outside the video.")
            ids = self._class_ids()
            boxes = []
            for b in fr.get("boxes") or []:
                if b["cls"] not in ids:
                    raise LabelError("Unknown label on a box.")
                x, y = min(max(float(b["x"]), 0.0), 1.0), min(max(float(b["y"]), 0.0), 1.0)
                w, h = min(max(float(b["w"]), 0.0), 1.0 - x), min(max(float(b["h"]), 0.0), 1.0 - y)
                if w * (it.get("w") or 1000) < 2 or h * (it.get("h") or 1000) < 2:
                    continue                                    # a stray click, not a box
                boxes.append({"id": b.get("id") or new_id(6), "cls": b["cls"],
                              "x": round(x, 5), "y": round(y, 5), "w": round(w, 5), "h": round(h, 5)})
            tags = [t for t in dict.fromkeys(fr.get("tags") or []) if t in ids]
            done = bool(fr.get("done")) or bool(boxes) or bool(tags)
            frames = [x for x in self.data["frames"] if not (x["item"] == it["id"] and x["f"] == f)]
            row = None
            if boxes or tags or done:
                row = {"item": it["id"], "f": f, "boxes": boxes, "tags": tags, "done": done}
                frames.append(row)
            frames.sort(key=lambda x: (x["item"], x["f"]))
            self.data["frames"] = frames
            self.save()
            return row


class Store:
    def __init__(self):
        self._lock = threading.Lock()
        self._projects: Dict[str, Project] = {}
        self._loaded = False

    def _load_all(self) -> None:
        if self._loaded:
            return
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for d in sorted(DATA_DIR.iterdir()):
            pj = d / "project.json"
            if d.is_dir() and _PID.match(d.name) and pj.is_file():
                try:
                    self._projects[d.name] = Project(d.name, json.loads(pj.read_text(encoding="utf-8")))
                except Exception:
                    pass                                     # a broken file never takes the app down
        self._loaded = True

    def list(self) -> List[dict]:
        with self._lock:
            self._load_all()
            ps = list(self._projects.values())
        return sorted((p.summary() for p in ps), key=lambda s: -(s.get("updated") or s["created"]))

    def get(self, pid: str) -> Project:
        with self._lock:
            self._load_all()
            p = self._projects.get(pid) if _PID.match(pid or "") else None
        if p is None:
            raise LabelError("That project no longer exists.", 404)
        return p

    def create(self, name: str, classes: List[str]) -> Project:
        name = re.sub(r"\s+", " ", name or "").strip()[:60]
        if not name:
            raise LabelError("Give the project a name.")
        with self._lock:
            self._load_all()
            pid = new_id(12)
            (DATA_DIR / pid / "media").mkdir(parents=True)
            data = {"version": 1, "id": pid, "name": name, "created": _now(), "updated": _now(),
                    "classes": [], "items": [], "segments": [], "frames": []}
            p = Project(pid, data)
            p.save()
            self._projects[pid] = p
        if classes:
            p.set_classes([{"name": c} for c in classes])
        return p

    def rename(self, pid: str, name: str) -> dict:
        p = self.get(pid)
        name = re.sub(r"\s+", " ", name or "").strip()[:60]
        if not name:
            raise LabelError("Give the project a name.")
        with p.lock:
            p.data["name"] = name
            p.save()
        return p.summary()

    def delete(self, pid: str) -> None:
        p = self.get(pid)
        with self._lock:
            self._projects.pop(pid, None)
        target = p.dir.resolve()
        if target.parent == DATA_DIR and _PID.match(target.name):
            shutil.rmtree(target, ignore_errors=True)


store = Store()
