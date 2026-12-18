"""
Build the zip the Colab notebook runs:

    python -m gpu_worker.pack          ->  dist/sightwatch_gpu_worker.zip

It holds the worker code, the two AI engines (the same files SightWatch runs) and their model files:
the fine-tuned VideoMAE vandalism model, the smoking classifier bundle and YOLO11s. SigLIP is not
included; the worker downloads it from Hugging Face (fast inside Colab).

Upload the zip to Google Drive as  My Drive/SightWatch/sightwatch_gpu_worker.zip . Run this again
and re-upload after changing a model or the code.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "dist" / "sightwatch_gpu_worker.zip"
CODE = [
    "runtime_tuning.py",
    "gpu_worker/__init__.py",
    "gpu_worker/protocol.py",
    "gpu_worker/server.py",
    "gpu_worker/run.py",
    "vandalism_guard/__init__.py",
    "vandalism_guard/engine.py",
    "smoking_guard/__init__.py",
    "smoking_guard/engine.py",
]
VANDAL_FILES = ("config.json", "model.safetensors", "preprocessor_config.json")


def _version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return ""


def requirements() -> str:
    """Colab already has torch (with CUDA), numpy, OpenCV and Pillow: add only what is missing, at
    least the versions SightWatch itself runs, so the model code behaves the same. nvidia-ml-py
    reads the GPU's utilisation for SightWatch's GPU pill."""
    lines = ["fastapi>=0.110", "uvicorn[standard]>=0.29", "nvidia-ml-py"]
    for dist in ("transformers", "ultralytics"):
        v = _version(dist)
        lines.append(f"{dist}>={v}" if v else dist)
    return "\n".join(lines) + "\n"


def collect():
    """[(source path, path in the zip)] plus notes about anything missing."""
    sys.path.insert(0, str(ROOT))
    from smoking_guard import engine as smoking
    from vandalism_guard.engine import find_model_dir

    files, notes = [(ROOT / p, p) for p in CODE], []
    vdir = find_model_dir()
    if vdir is None:
        notes.append("vandalism model NOT found (models/vandalism_model or tests/vandalism_model): "
                     "the worker will report it as missing and SightWatch keeps vandalism on its CPU")
    else:
        files += [(vdir / n, f"models/vandalism_model/{n}") for n in VANDAL_FILES if (vdir / n).exists()]
    sdir = smoking.MODEL_DIR
    if sdir.is_dir():
        names = {p.name for p in sdir.iterdir() if p.is_file()}
        for p in sorted(sdir.iterdir()):
            if not p.is_file() or p.suffix not in (".json", ".npz", ".joblib"):
                continue
            # the .npz export is enough; .joblib only when there is no .npz (it needs scikit-learn)
            if p.suffix == ".joblib" and p.with_suffix(".npz").name in names:
                continue
            files.append((p, f"models/{sdir.name}/{p.name}"))
    else:
        notes.append(f"smoking bundle {sdir} NOT found: the worker will score smoking with zero-shot only")
    yolo = ROOT / "models" / "yolo11s.pt"
    if yolo.exists():
        files.append((yolo, "models/yolo11s.pt"))
    else:
        notes.append("models/yolo11s.pt not found: the worker downloads it on first start")
    return files, notes, sdir.name


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m gpu_worker.pack", description=__doc__.strip().splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    files, notes, smoke_bundle = collect()
    missing = [str(src) for src, _ in files if not src.exists()]
    if missing:
        raise SystemExit("Missing files:\n  " + "\n  ".join(missing))

    versions = {d: _version(d) for d in ("torch", "transformers", "ultralytics", "numpy", "opencv-python")}
    info = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0],
            "smoking_bundle": smoke_bundle, "sightwatch_versions": versions}
    readme = (f"SightWatch GPU worker bundle, built {info['created']}\n"
              f"  smoking bundle: {smoke_bundle}\n"
              f"  files: {len(files)}  (" + ", ".join(sorted({a.split('/')[0] for _, a in files})) + ")\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".part")
    with zipfile.ZipFile(tmp, "w") as z:
        for src, arc in files:
            stored = src.suffix in (".safetensors", ".pt", ".npz")    # already compressed / binary
            z.write(src, arc, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
        z.writestr("gpu_worker/requirements-worker.txt", requirements(), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("gpu_worker/BUNDLE.txt", readme, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("gpu_worker/bundle.json", json.dumps(info, indent=2), compress_type=zipfile.ZIP_DEFLATED)
    tmp.replace(args.out)

    size_mb = args.out.stat().st_size / 2**20
    print(f"Wrote {args.out}  ({size_mb:.0f} MB, {len(files)} files)")
    for note in notes:
        print(f"  note: {note}")
    print("\nNext:\n"
          "  1. Upload it to Google Drive as  My Drive/SightWatch/sightwatch_gpu_worker.zip\n"
          "  2. Open gpu_worker/SightWatch_GPU_Worker.ipynb in Colab (File > Upload notebook),\n"
          "     choose a T4 GPU runtime and run all cells.\n"
          "  3. In SightWatch: Settings > GPU server > switch on 'Use a GPU server' and paste the\n"
          "     Server URL it prints.")


if __name__ == "__main__":
    main()
