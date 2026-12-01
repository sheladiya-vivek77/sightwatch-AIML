"""Turn a detection + skeleton into robust features, and decide if the skeleton can be trusted.

Most false alarms come from judging posture when the body is not fully visible
(webcam at a desk, person at the frame edge, legs behind machinery): the pose model
then *hallucinates* hips/knees and every angle derived from them is garbage.
So every sample carries a ``valid`` flag, and the fall logic only trusts valid samples
as its "this person was standing" baseline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from .calibration import SolvedCalibration

# COCO keypoint indices
L_SH, R_SH = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANK, R_ANK = 15, 16
CORE = (L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK)


@dataclass
class PoseFeatures:
    ts: float                       # stream time in seconds
    track_id: int
    box: tuple                      # x1, y1, x2, y2
    cx: float
    cy: float
    height: float                   # box height (px)
    width: float
    aspect: float                   # width / height
    sh_y: Optional[float]           # shoulder-centre y (None if not reliably seen)
    hip_y: Optional[float]
    torso_angle: Optional[float]    # 0 = vertical, 90 = horizontal; None if unreliable
    n_joints: int = 0               # reliable core joints, out of 8
    valid: bool = False             # full body visible and trustworthy
    clipped: bool = False           # box touches the frame border
    frame_h: Optional[float] = None
    # --- 3D cube calibration fields (None when uncalibrated) ---
    world_xy: Optional[tuple] = None        # (X, Y) meters on floor Z=0
    expected_h: Optional[float] = None      # expected standing px height at (X, Y)
    norm_height: Optional[float] = None     # height / expected_h (~1.0 standing)
    sh_elev_norm: Optional[float] = None    # shoulder elevation along local +Z / expected_h
    up_vec: Optional[tuple] = None          # unit (dx, dy) pointing along local 3D +Z
    calibrated: bool = False


def extract_features(ts, track_id, box, kxy, kconf, kpt_conf=0.5, frame_wh=None,
                     edge_margin=0.01, min_height_frac=0.10, require_full_body=True,
                     calibration: Optional[SolvedCalibration] = None) -> PoseFeatures:
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)

    fw = fh = None
    clipped = False
    if frame_wh:
        fw, fh = frame_wh
        mx, my = edge_margin * fw, edge_margin * fh
        clipped = x1 <= mx or y1 <= my or x2 >= fw - mx or y2 >= fh - my

    def ok(i) -> bool:
        x, y = float(kxy[i][0]), float(kxy[i][1])
        if kconf[i] < kpt_conf or (x == 0.0 and y == 0.0):
            return False                                   # missing
        return fw is None or (0 <= x <= fw and 0 <= y <= fh)   # hallucinated off-screen joints

    good = {i: ok(i) for i in CORE}
    n_joints = sum(good.values())

    def mid(a, b):
        pts = [kxy[i] for i in (a, b) if good[i]]
        return np.mean(pts, axis=0) if pts else None

    sh, hip = mid(L_SH, R_SH), mid(L_HIP, R_HIP)

    # Anchor foot pixel on floor plane (prefer ankle midpoint, fallback to box bottom-center)
    ank_pts = [kxy[i] for i in (L_ANK, R_ANK) if good[i]]
    if ank_pts:
        foot_pt = np.mean(ank_pts, axis=0)
        foot_u, foot_v = float(foot_pt[0]), float(foot_pt[1])
    else:
        foot_u, foot_v = (x1 + x2) * 0.5, y2

    world_xy = expected_h = norm_height = sh_elev_norm = up_vec = None
    calibrated = False
    ref_w, ref_h, ref_aspect = w, h, (w / h)
    if calibration is not None:
        cal_res = calibration.local_up_and_height(foot_u, foot_v, ref_person_m=1.70)
        if cal_res is not None:
            fx, fy, up_dx, up_dy, exp_h = cal_res
            world_xy = (fx, fy)
            expected_h = exp_h
            up_vec = (up_dx, up_dy)
            calibrated = True

            # Transform person geometry into the calibrated 3D Reference Frame (right_vec, up_vec)
            right_dx, right_dy = -up_dy, up_dx
            pts_ok = [
                (float(kxy[i][0]), float(kxy[i][1]))
                for i in range(len(kxy))
                if kconf[i] >= kpt_conf and float(kxy[i][0]) > 0.0 and float(kxy[i][1]) > 0.0
            ]
            if len(pts_ok) >= 5:
                u_vals = [px * right_dx + py * right_dy for px, py in pts_ok]
                v_vals = [px * up_dx + py * up_dy for px, py in pts_ok]
                k_w = max(u_vals) - min(u_vals)
                k_h = max(v_vals) - min(v_vals)
                if k_h >= 8.0 or k_w >= 8.0:
                    # Slight vertical scale guard when head/feet keypoints are slightly inset vs bbox
                    ref_h = max(k_h * 1.12, 1.0)
                    ref_w = max(k_w * 1.12, 1.0)
                    ref_aspect = ref_w / ref_h

            norm_height = max(ref_h, h * abs(up_dy)) / exp_h
            if sh is not None:
                sh_elev_px = (float(sh[0]) - foot_u) * up_dx + (float(sh[1]) - foot_v) * up_dy
                sh_elev_norm = sh_elev_px / exp_h

    angle = None
    if sh is not None and hip is not None:
        dx, dy = float(sh[0] - hip[0]), float(sh[1] - hip[1])
        torso_len = math.hypot(dx, dy)
        if torso_len >= 0.10 * h:                  # too short = foreshortened/noisy
            if up_vec is not None:
                # Angle relative to local 3D gravity-up vector (handles camera pitch & roll)
                cos_a = max(-1.0, min(1.0, (dx * up_vec[0] + dy * up_vec[1]) / torso_len))
                angle = math.degrees(math.acos(cos_a))
            elif torso_len >= 0.12 * h:
                angle = math.degrees(math.atan2(abs(dx), abs(dy)))

    legs_ok = sum(good[i] for i in (L_KNEE, R_KNEE, L_ANK, R_ANK))
    ankle_y = [kxy[i][1] for i in (L_ANK, R_ANK) if good[i]]
    # feet must be near the bottom of the box, otherwise the "legs" are probably hallucinated
    feet_at_bottom = bool(ankle_y) and (y2 - max(ankle_y)) <= 0.20 * h

    tall_enough = fh is None or h >= min_height_frac * fh
    if require_full_body:
        valid = (sh is not None and hip is not None and angle is not None and legs_ok >= 2
                 and n_joints >= 5 and feet_at_bottom and not clipped and tall_enough)
    else:
        valid = sh is not None and hip is not None and angle is not None and tall_enough

    return PoseFeatures(
        ts=ts, track_id=int(track_id), box=(x1, y1, x2, y2), cx=(x1 + x2) / 2.0,
        cy=(y1 + y2) / 2.0, height=ref_h, width=ref_w, aspect=ref_aspect,
        sh_y=None if sh is None else float(sh[1]),
        hip_y=None if hip is None else float(hip[1]),
        torso_angle=angle, n_joints=n_joints, valid=valid, clipped=clipped,
        frame_h=float(fh) if fh is not None else None,
        world_xy=world_xy, expected_h=expected_h, norm_height=norm_height,
        sh_elev_norm=sh_elev_norm, up_vec=up_vec, calibrated=calibrated)
