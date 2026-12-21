"""
Real / False alarm reviews of alerts, from the console's alert list.

Every review is appended to output/feedback/alerts.jsonl (one JSON line per verdict, the latest line
for an event wins), so the real false-alarm rate per camera and per model version can be measured.

For smoking alerts, the flagged person's upper-body crop (saved by smoking_guard when the alert
fired, exactly what the model scored) is also added to the Label studio project "Smoking alert
review" as an image labelled "smoking" (Real) or "not smoking" (False alarm). Export that project
as "Frames / images" and the crops are ready to add to the smoking classifier's training data:
false alarms are the most useful examples there are, because they are the model's own mistakes.
Changing the verdict relabels the images; clearing it removes them.
"""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

from .store import DATA_DIR, ROOT_DIR, LabelError, new_id, store

OUTPUT_DIR = (ROOT_DIR / "output").resolve()
LOG_FILE = OUTPUT_DIR / "feedback" / "alerts.jsonl"
POINTER = DATA_DIR / "alert_review.json"      # {"smoking": project id}
PROJECTS = {"smoking": ("Smoking alert review", ["smoking", "not smoking"])}
VERDICTS = {"real", "false"}

_lock = threading.Lock()


def _review_project(kind: str):
    """The Label studio project for this alert kind (made on first use, remade if deleted)."""
    name, classes = PROJECTS[kind]
    try:
        ptr = json.loads(POINTER.read_text(encoding="utf-8"))
    except Exception:
        ptr = {}
    pid = ptr.get(kind)
    if pid:
        try:
            return store.get(pid)
        except LabelError:
            pass
    p = store.create(name, classes)
    ptr[kind] = p.id
    POINTER.parent.mkdir(parents=True, exist_ok=True)
    POINTER.write_text(json.dumps(ptr), encoding="utf-8")
    return p


def _class_id(p, verdict: str) -> str:
    want = PROJECTS["smoking"][1][0 if verdict == "real" else 1]
    for c in p.data["classes"]:
        if c["name"].lower() == want:
            return c["id"]
    p.set_classes(p.data["classes"] + [{"name": want}])      # someone renamed or removed it
    return next(c["id"] for c in p.data["classes"] if c["name"] == want)


def _output_file(rel: Optional[str]) -> Optional[Path]:
    if not rel:
        return None
    f = (ROOT_DIR / rel.replace("\\", "/")).resolve()
    return f if f.is_relative_to(OUTPUT_DIR) and f.is_file() else None


def _sync_label_studio(alert: dict, verdict: Optional[str]) -> dict:
    """Add / relabel / remove this alert's crops in the review project. Returns the review's
    Label studio part: {project, items, note}."""
    old = alert.get("review") or {}
    items, pid = list(old.get("items") or []), old.get("project")
    p = None
    if pid:
        try:
            p = store.get(pid)
        except LabelError:
            items, p = [], None
    if verdict is None:
        if p is not None:
            for iid in items:
                try:
                    p.remove_item(iid)
                except LabelError:
                    pass
        return {"project": None, "items": [], "note": None}
    if p is None:
        p = _review_project("smoking")
        items = []
    cls = _class_id(p, verdict)
    live = {it["id"] for it in p.data["items"]}
    items = [i for i in items if i in live]
    if not items:
        crops = (alert.get("details") or {}).get("crops") or []
        for k, c in enumerate(crops):
            src = _output_file(c.get("path"))
            if src is None:
                continue
            dest = p.dir / "media" / f"{new_id(8)}_{src.stem}{src.suffix.lower()}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            name = f"{alert.get('camera_name') or alert.get('camera_id')} {alert.get('time_str', '')} #{k + 1}"
            items.append(p.add_item(dest, name.strip(), f"media/{dest.name}")["id"])
        if not items:
            return {"project": p.id, "items": [],
                    "note": "No person crop was saved with this alert (alerts from before this update)."}
    for iid in items:
        p.put_frame({"item": iid, "f": 0, "boxes": [], "tags": [cls], "done": True})
    return {"project": p.id, "items": items, "note": None}


def review(alert: dict, verdict: Optional[str], note: str = "") -> dict:
    """Record a verdict ("real" | "false" | None to clear) on an alert dict (changed in place)."""
    if verdict is not None and verdict not in VERDICTS:
        raise LabelError("The verdict must be 'real' or 'false'.")
    with _lock:
        ls = {"project": None, "items": [], "note": None}
        if alert.get("kind") in PROJECTS and not alert.get("test"):
            ls = _sync_label_studio(alert, verdict)
        rv = None if verdict is None else {"verdict": verdict, "at": time.time(), "note": note[:300] or None, **ls}
        if rv is None:
            alert.pop("review", None)
        else:
            alert["review"] = rv
        d = alert.get("details") or {}
        row = {"at": time.time(), "event_id": alert.get("event_id"), "camera_id": alert.get("camera_id"),
               "camera_name": alert.get("camera_name"), "kind": alert.get("kind"), "ts": alert.get("ts"),
               "verdict": verdict, "note": note[:300] or None,
               "score": d.get("combo", d.get("smoothed_p")), "threshold": d.get("threshold"),
               "rule": d.get("rule"), "person_px": d.get("person_px"), "model": d.get("model"),
               "snapshot": d.get("snapshot"), "crops": [c.get("path") for c in d.get("crops") or []]}
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return alert


def stats() -> dict:
    """Latest verdict per alert -> counts per kind and per camera: {kind: {real, false, cameras: {...}}}."""
    latest = {}
    try:
        with open(LOG_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                latest[r.get("event_id")] = r
    except FileNotFoundError:
        pass
    out: dict = {}
    for r in latest.values():
        if r.get("verdict") not in VERDICTS:
            continue
        k = out.setdefault(r.get("kind") or "other", {"real": 0, "false": 0, "cameras": {}})
        k[r["verdict"]] += 1
        cam = k["cameras"].setdefault(r.get("camera_name") or r.get("camera_id") or "?", {"real": 0, "false": 0})
        cam[r["verdict"]] += 1
    for k in out.values():
        n = k["real"] + k["false"]
        k["false_alarm_rate"] = round(k["false"] / n, 3) if n else None
    return out
