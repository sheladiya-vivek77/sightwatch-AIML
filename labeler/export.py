"""Turn a labelling project into one training zip.

    <name>/
      README.txt  classes.txt  annotations.json  report.json
      detect/     YOLO detection: data.yaml, images/{train,val}/*.jpg, labels/{train,val}/*.txt
      clips/      {train,val}/<label>/*.mp4   trimmed clips (action models such as VideoMAE)
      frames/     {train,val}/<label>/*.jpg   frames sampled from clips + whole-frame labels
      crops/      {train,val}/<label>/*.jpg   the inside of every box (crop classifiers)

Train/val is split by source video or image, never by frame: neighbouring frames of one video
are near copies, and having them on both sides would make validation look far better than it is.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from .media import VideoReader, jpeg, read_image
from .store import LabelError, Project, safe_name

FORMATS = ("detect", "clips", "frames", "crops")
DEFLATE = dict(compress_type=zipfile.ZIP_DEFLATED)


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def split_items(snap: dict, val_frac: float, seed: str = "") -> Dict[str, str]:
    """item id -> 'train' | 'val'. Deterministic. Every label that appears in two or more videos or
    images gets at least one of them in val, and keeps at least one in train."""
    items = sorted((it["id"] for it in snap["items"]), key=lambda i: _h(seed + i))
    has: Dict[str, set] = {i: set() for i in items}
    for s in snap["segments"]:
        has.setdefault(s["item"], set()).add(s["cls"])
    for f in snap["frames"]:
        has.setdefault(f["item"], set()).update(b["cls"] for b in f["boxes"])
        has[f["item"]].update(f["tags"])
    used = [i for i in items if has.get(i)]
    split = {i: "train" for i in items}
    if len(used) < 2 or val_frac <= 0:
        return split
    target = max(1, round(len(used) * val_frac))

    def train_ok_without(i: str) -> bool:
        return all(any(c in has[j] for j in used if j != i and split[j] == "train") for c in has[i])

    by_rarity = sorted({c for i in used for c in has[i]}, key=lambda c: sum(c in has[i] for i in used))
    for c in by_rarity:                     # cover each label in val first, rarest label first
        holders = [i for i in used if c in has[i]]
        if len(holders) < 2 or any(split[i] == "val" for i in holders):
            continue
        for i in holders:
            if train_ok_without(i):
                split[i] = "val"
                break
    for i in used:                          # then fill up to the target share
        if sum(v == "val" for v in split.values()) >= target:
            break
        if split[i] == "train" and train_ok_without(i):
            split[i] = "val"
    return split


class Exporter:
    def __init__(self, project: Project, opts: dict, job: dict):
        self.p = project
        self.snap = project.snapshot()
        self.opts = opts
        self.job = job
        self.formats = [f for f in FORMATS if f in (opts.get("formats") or FORMATS)]
        self.classes = self.snap["classes"]
        self.cidx = {c["id"]: i for i, c in enumerate(self.classes)}
        names, seen = {}, set()
        for c in self.classes:                      # folder-safe, unique label names
            n = safe_name(c["name"].replace(" ", "_"), 40)
            base, k = n, 2
            while n.lower() in seen:
                n, k = f"{base}_{k}", k + 1
            seen.add(n.lower())
            names[c["id"]] = n
        self.cname = names
        self.items = {it["id"]: it for it in self.snap["items"]}
        self.split = split_items(self.snap, float(opts.get("val", 0.2)), self.snap["id"])
        self.counts: Dict[str, Dict[str, Dict[str, int]]] = {f: {"train": {}, "val": {}} for f in FORMATS}
        self.warnings: List[str] = []

    # ------------------------------------------------------------------ helpers
    def _count(self, fmt: str, split: str, label: str, n: int = 1) -> None:
        d = self.counts[fmt][split]
        d[label] = d.get(label, 0) + n

    def _progress(self, done: float, msg: str) -> None:
        self.job.update(progress=round(min(max(done, 0.0), 0.99), 3), message=msg)
        if self.job.get("cancel"):
            raise LabelError("Export cancelled.")

    @staticmethod
    def _stem(it: dict) -> str:
        return f"{safe_name(Path(it['name']).stem, 32)}_{it['id']}"

    # ------------------------------------------------------------------ main
    def run(self, out_path: Path) -> dict:
        root = safe_name(self.opts.get("name") or self.snap["name"], 48)
        part = out_path.with_suffix(".part")
        work = sum((s["end"] - s["start"]) for s in self.snap["segments"]) + 0.2 * len(self.snap["frames"]) + 1e-6
        self._done = 0.0
        self._work = work
        try:
            with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
                self.zf, self.root = zf, root
                if {"clips", "frames"} & set(self.formats):
                    self._segments()
                if {"detect", "crops", "frames"} & set(self.formats):
                    self._keyframes()
                self._manifest()
            part.replace(out_path)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        return self._report()

    def _segments(self) -> None:
        fps_out = float(self.opts.get("frame_fps", 2.0))
        segs = sorted(self.snap["segments"], key=lambda s: (s["item"], s["start"]))
        for k, s in enumerate(segs):
            it = self.items.get(s["item"])
            if not it or s["cls"] not in self.cidx:
                continue
            split, label = self.split[it["id"]], self.cname[s["cls"]]
            fps = float(it["fps"]) or 25.0
            f0 = max(0, int(round(s["start"] * fps)))
            f1 = min(int(it["frames"]), int(round(s["end"] * fps)))
            if f1 <= f0:
                continue
            step = max(1, round(fps / fps_out)) if fps_out > 0 else 0
            name = f"{self._stem(it)}_{f0:06d}-{f1:06d}"
            self._progress(self._done / self._work, f"Clip {k + 1} of {len(segs)}: {it['name']}")
            path = self.p.item_path(it)
            cap = cv2.VideoCapture(str(path))
            writer, tmp = None, None
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
                if "clips" in self.formats:
                    tmp = self.p.dir / "exports" / f".clip_{s['id']}.mp4"
                    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (it["w"], it["h"]))
                    if not writer.isOpened():
                        raise LabelError("Can't write video clips on this computer (no mp4 encoder).")
                n = 0
                for f in range(f0, f1):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame.shape[1] != it["w"] or frame.shape[0] != it["h"]:
                        frame = cv2.resize(frame, (it["w"], it["h"]))
                    if writer is not None:
                        writer.write(frame)
                    n += 1
                    if "frames" in self.formats and step and (f - f0) % step == 0:
                        self.zf.writestr(f"{self.root}/frames/{split}/{label}/{name}_{f:06d}.jpg", jpeg(frame, 95))
                        self._count("frames", split, label)
                    if n % 30 == 0:
                        self._progress((self._done + n / fps) / self._work, f"Clip {k + 1} of {len(segs)}: {it['name']}")
                if writer is not None:
                    writer.release()
                    writer = None
                    if n:
                        self.zf.write(tmp, f"{self.root}/clips/{split}/{label}/{name}.mp4")
                        self._count("clips", split, label)
                if n < f1 - f0:
                    self.warnings.append(f"'{it['name']}': only {n} of {f1 - f0} frames of a clip could be read.")
            finally:
                cap.release()
                if writer is not None:
                    writer.release()
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
            self._done += s["end"] - s["start"]

    def _keyframes(self) -> None:
        frames = self.snap["frames"]
        any_boxes = any(f["boxes"] for f in frames)
        pad = float(self.opts.get("crop_pad", 0.1))
        readers: Dict[str, VideoReader] = {}
        try:
            for k, fr in enumerate(frames):
                it = self.items.get(fr["item"])
                if not it:
                    continue
                self._progress(self._done / self._work, f"Frame {k + 1} of {len(frames)}")
                # a frame with whole-frame labels but no boxes is not a "nothing here" example
                need_detect = "detect" in self.formats and any_boxes and (fr["boxes"] or (fr["done"] and not fr["tags"]))
                need_crops = "crops" in self.formats and fr["boxes"]
                need_tags = "frames" in self.formats and fr["tags"]
                if not (need_detect or need_crops or need_tags):
                    continue
                path = self.p.item_path(it)
                if it["kind"] == "image":
                    img = read_image(path)
                else:
                    r = readers.get(it["id"])
                    if r is None:
                        r = readers[it["id"]] = VideoReader(path)
                    try:
                        img = r.read(fr["f"])
                    except LabelError as e:
                        self.warnings.append(str(e))
                        continue
                H, W = img.shape[:2]
                split = self.split[it["id"]]
                name = f"{self._stem(it)}_{fr['f']:06d}"
                if need_detect:
                    self.zf.writestr(f"{self.root}/detect/images/{split}/{name}.jpg", jpeg(img, 95))
                    lines = [f"{self.cidx[b['cls']]} {b['x'] + b['w'] / 2:.6f} {b['y'] + b['h'] / 2:.6f} "
                             f"{b['w']:.6f} {b['h']:.6f}" for b in fr["boxes"] if b["cls"] in self.cidx]
                    self.zf.writestr(f"{self.root}/detect/labels/{split}/{name}.txt",
                                     "\n".join(lines) + ("\n" if lines else ""), **DEFLATE)
                    self._count("detect", split, "images")
                    self._count("detect", split, "boxes", len(lines))
                    if not lines:
                        self._count("detect", split, "empty images")
                if need_crops:
                    for b in fr["boxes"]:
                        if b["cls"] not in self.cidx:
                            continue
                        px, py = b["w"] * pad * W, b["h"] * pad * H
                        x0, y0 = max(0, int(b["x"] * W - px)), max(0, int(b["y"] * H - py))
                        x1 = min(W, int(round((b["x"] + b["w"]) * W + px)))
                        y1 = min(H, int(round((b["y"] + b["h"]) * H + py)))
                        if x1 - x0 < 4 or y1 - y0 < 4:
                            continue
                        label = self.cname[b["cls"]]
                        self.zf.writestr(f"{self.root}/crops/{split}/{label}/{name}_{b['id']}.jpg",
                                         jpeg(img[y0:y1, x0:x1], 95))
                        self._count("crops", split, label)
                if need_tags:
                    for t in fr["tags"]:
                        if t in self.cidx:
                            label = self.cname[t]
                            self.zf.writestr(f"{self.root}/frames/{split}/{label}/{name}.jpg", jpeg(img, 95))
                            self._count("frames", split, label)
                self._done += 0.2
        finally:
            for r in readers.values():
                r.close()

    def _manifest(self) -> None:
        names = [self.cname[c["id"]] for c in self.classes]
        det = self.counts["detect"]
        if det["train"].get("images"):
            has_val = bool(det["val"].get("images"))
            yaml = ["# YOLO detection dataset (Ultralytics). Paths are relative to this file's folder.",
                    "train: images/train", f"val: images/{'val' if has_val else 'train'}",
                    f"nc: {len(names)}", "names:"] + [f"  {i}: {json.dumps(n)}" for i, n in enumerate(names)]
            self.zf.writestr(f"{self.root}/detect/data.yaml", "\n".join(yaml) + "\n", **DEFLATE)
            if not has_val:
                self.warnings.append("Detection has no validation images (every box is in one video or image); "
                                     "data.yaml validates on the training images.")
        for fmt in ("clips", "frames", "crops"):
            tr, va = set(self.counts[fmt]["train"]), set(self.counts[fmt]["val"])
            if tr or va:
                if len(tr | va) < 2:
                    self.warnings.append(f"{fmt}: only one label ({', '.join(tr | va)}). A classifier needs examples of "
                                         "at least two labels, e.g. the thing to detect and 'normal'.")
                miss = sorted(tr - va)
                if miss:
                    self.warnings.append(f"{fmt}: no validation examples for {', '.join(miss)} "
                                         "(those labels come from a single video). Label more videos.")
        snap = dict(self.snap)
        snap["split"] = self.split
        snap["exported"] = time.strftime("%Y-%m-%d %H:%M:%S")
        snap["class_folders"] = {c["id"]: self.cname[c["id"]] for c in self.classes}
        for it in snap["items"]:
            it.pop("src", None)                     # no local paths in the zip
        self.zf.writestr(f"{self.root}/annotations.json", json.dumps(snap, indent=1), **DEFLATE)
        self.zf.writestr(f"{self.root}/classes.txt", "\n".join(names) + "\n", **DEFLATE)
        self.zf.writestr(f"{self.root}/report.json", json.dumps(self._report(), indent=1), **DEFLATE)
        self.zf.writestr(f"{self.root}/README.txt", README.format(
            name=self.snap["name"], when=snap["exported"], labels=", ".join(names) or "(none)",
            items=len(self.items), val=sum(v == "val" for v in self.split.values())), **DEFLATE)

    def _report(self) -> dict:
        counts = {f: v for f, v in self.counts.items() if v["train"] or v["val"]}
        return {"counts": counts, "warnings": self.warnings,
                "split": {"train": sum(v == "train" for v in self.split.values()),
                          "val": sum(v == "val" for v in self.split.values())}}


README = """SightWatch training dataset: {name}
Exported {when}. Labels: {labels}
{items} videos/images, {val} of them held out for validation (split by video, never by frame).

detect/   YOLO detection: point Ultralytics at detect/data.yaml
clips/    train|val/<label>/*.mp4, trimmed clips for video classifiers (e.g. VideoMAE)
frames/   train|val/<label>/*.jpg, frames sampled from the clips + whole-frame labels (image classifiers)
crops/    train|val/<label>/*.jpg, the inside of every box (crop classifiers)
annotations.json  every label, box and clip, with the train/val split (re-importable)
report.json       counts per folder and label, and warnings

Train it with SightWatch_Train.ipynb in Colab: upload this zip to Drive, set DATASET_ZIP, run all.
"""


class ExportJobs:
    def __init__(self):
        self._lock = threading.Lock()
        self.jobs: Dict[str, dict] = {}            # project id -> latest job

    def start(self, project: Project, opts: dict) -> dict:
        with self._lock:
            cur = self.jobs.get(project.id)
            if cur and cur["state"] == "running":
                raise LabelError("An export of this project is already running.", 409)
            snap = project.summary()
            if not (snap["segments"] or snap["frames"]):
                raise LabelError("Nothing to export yet: trim a clip or draw a box first.")
            out_dir = project.dir / "exports"
            out_dir.mkdir(exist_ok=True)
            fname = f"{safe_name(opts.get('name') or snap['name'], 48)}_{time.strftime('%Y%m%d-%H%M%S')}.zip"
            job = {"state": "running", "file": fname, "progress": 0.0, "message": "Starting", "started": time.time()}
            self.jobs[project.id] = job

        def work():
            try:
                rep = Exporter(project, opts, job).run(out_dir / fname)
                job.update(state="done", progress=1.0, message="Ready", report=rep,
                           bytes=(out_dir / fname).stat().st_size, finished=time.time())
            except LabelError as e:
                job.update(state="error", message=str(e))
            except Exception as e:                    # noqa: BLE001 - shown to the user, logged
                traceback.print_exc()
                job.update(state="error", message=f"Export failed: {e}")

        threading.Thread(target=work, name=f"label-export-{project.id}", daemon=True).start()
        return dict(job)

    def status(self, pid: str) -> Optional[dict]:
        j = self.jobs.get(pid)
        return {k: v for k, v in j.items() if k != "cancel"} if j else None

    def cancel(self, pid: str) -> None:
        j = self.jobs.get(pid)
        if j and j["state"] == "running":
            j["cancel"] = True


jobs = ExportJobs()


def list_exports(project: Project) -> List[dict]:
    d = project.dir / "exports"
    if not d.is_dir():
        return []
    out = [{"file": p.name, "bytes": p.stat().st_size, "created": p.stat().st_mtime} for p in d.glob("*.zip")]
    return sorted(out, key=lambda e: -e["created"])
