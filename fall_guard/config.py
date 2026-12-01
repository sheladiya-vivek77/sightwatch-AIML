"""Typed, strictly validated configuration (typos in keys fail loudly)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DetectorCfg:
    model: str = "yolo11n-pose.pt"
    device: str = "cpu"
    imgsz: int = 480
    conf: float = 0.4
    kpt_conf: float = 0.5
    tracker: str = "bytetrack.yaml"
    process_fps: float = 10.0
    require_full_body: bool = True   # only trust people whose whole body is visible
    edge_margin: float = 0.01        # box within this fraction of the frame border = clipped
    min_height_frac: float = 0.10    # ignore people smaller than this fraction of frame height


@dataclass
class FallCfg:
    history_secs: float = 10.0
    # --- onset: fast drop ---
    drop_window_secs: float = 0.9
    slice_secs: float = 0.4          # median slice at the start / end of the window
    drop_ratio: float = 0.40         # shoulder AND box-top drop as a fraction of standing height
    combo_drop_ratio: float = 0.25   # smaller drop is accepted together with a big tilt
    angle_jump_deg: float = 40.0
    min_baseline_secs: float = 1.0   # must have seen the person standing (full body) this long
    # --- lying posture: needs >= 2 of 3 cues ---
    horizontal_angle: float = 70.0   # cue 1: torso angle from vertical
    lying_aspect: float = 1.3        # cue 2: box width / height
    collapse_ratio: float = 0.50     # cue 3: box height / standing height
    upright_angle: float = 40.0      # baseline "standing/sitting upright"
    upright_aspect: float = 0.9
    posture_window_secs: float = 0.6
    settle_secs: float = 2.0         # time allowed to reach the ground after onset
    # --- confirmation ---
    confirm_secs: float = 4.0        # stay-down time before ALERT
    confirm_window_secs: float = 1.5 # posture must still be "lying" over this window
    critical_secs: float = 15.0
    occluded_min_visible_secs: float = 1.5  # may alert while hidden only after this much visible stay-down
    cooldown_secs: float = 3.0
    near_fall_enabled: bool = False  # stumble warnings are noisy without trained data; opt in
    near_fall_angle: float = 45.0
    # --- tracking ---
    lost_track_secs: float = 5.0
    lost_down_secs: float = 30.0
    orphan_secs: float = 3.0

    def validate(self) -> None:
        if self.upright_angle >= self.horizontal_angle:
            raise ValueError("fall.upright_angle must be < fall.horizontal_angle")
        if self.critical_secs <= self.confirm_secs:
            raise ValueError("fall.critical_secs must be > fall.confirm_secs")
        if not 0 < self.drop_ratio < 1.5 or self.combo_drop_ratio > self.drop_ratio:
            raise ValueError("fall.drop_ratio / combo_drop_ratio look wrong")
        if self.slice_secs * 2 > self.drop_window_secs + 1e-6:
            raise ValueError("fall.slice_secs must be <= half of fall.drop_window_secs")


@dataclass
class OutputCfg:
    dir: str = "output"
    pre_secs: float = 8.0
    post_secs: float = 12.0
    jpeg_quality: int = 80
    save_clips: bool = True
    webhook_url: str = ""


@dataclass
class CameraCfg:
    id: str
    source: Any
    name: str = ""
    enabled: bool = True
    process_fps: float | None = None
    ignore_zones: list = field(default_factory=list)
    fall: dict = field(default_factory=dict)


@dataclass
class AppCfg:
    detector: DetectorCfg = field(default_factory=DetectorCfg)
    fall: FallCfg = field(default_factory=FallCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    cameras: list = field(default_factory=list)
    log_level: str = "INFO"
    log_file: str = "logs/fall_guard.log"


def _build(cls, data: dict | None, where: str):
    data = data or {}
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown key(s) in {where}: {sorted(unknown)}")
    return cls(**data)


def camera_fall_cfg(app: AppCfg, cam: CameraCfg) -> FallCfg:
    """Global fall settings + this camera's overrides."""
    unknown = set(cam.fall) - {f.name for f in fields(FallCfg)}
    if unknown:
        raise ValueError(f"Unknown key(s) in cameras[{cam.id}].fall: {sorted(unknown)}")
    cfg = replace(app.fall, **cam.fall)
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> AppCfg:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    allowed = {"detector", "fall", "output", "cameras", "log_level", "log_file"}
    if set(raw) - allowed:
        raise ValueError(f"Unknown top-level key(s): {sorted(set(raw) - allowed)}")

    cams = [_build(CameraCfg, c, f"cameras[{i}]") for i, c in enumerate(raw.get("cameras") or [])]
    cfg = AppCfg(
        detector=_build(DetectorCfg, raw.get("detector"), "detector"),
        fall=_build(FallCfg, raw.get("fall"), "fall"),
        output=_build(OutputCfg, raw.get("output"), "output"),
        cameras=cams,
        log_level=raw.get("log_level", "INFO"),
        log_file=raw.get("log_file", "logs/fall_guard.log"),
    )
    cfg.fall.validate()

    ids = [c.id for c in cams]
    if len(ids) != len(set(ids)):
        raise ValueError("Camera ids must be unique")
    for c in cams:
        camera_fall_cfg(cfg, c)  # validates overrides early
    return cfg
