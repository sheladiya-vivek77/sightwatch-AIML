"""3D Cube Perspective Calibration for Fall Guard.

Converts an interactive 3D X*Y*Z calibration cube drawn on the live video feed
into a full 3D pinhole camera model (K, R, t) via cv2.solvePnP.

From (K, R, t), any detected person's pixel position on the floor plane (Z = 0)
gives:
  1. True 3D world position (X, Y) in meters on the floor.
  2. Exact local gravity-up 2D vector (up_dx, up_dy) at that pixel (compensating
     for ceiling pitch, roll, and perspective keystoning).
  3. Exact expected standing height in pixels at that floor distance (so walking
     toward or away from the camera never triggers false drop / collapse).
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# Default 2x2x2m 3D cube projected from a typical ceiling camera pose (normalized 0..1)
DEFAULT_CORNERS_NORM: List[List[float]] = [
    [0.3582, 0.7327],  # F0 (origin 0,0,0)
    [0.6418, 0.7327],  # F1 (+X)
    [0.6023, 0.4912],  # F2 (+X,+Y)
    [0.3977, 0.4912],  # F3 (+Y)
    [0.3193, 0.2348],  # T0 (+Z)
    [0.6807, 0.2348],  # T1 (+X,+Z)
    [0.6210, 0.1134],  # T2 (+X,+Y,+Z)
    [0.3790, 0.1134],  # T3 (+Y,+Z)
]


@dataclass
class CubeCalibration:
    """User-editable 3D calibration cube configuration (resolution-independent)."""

    enabled: bool = True
    corners_norm: List[List[float]] = field(
        default_factory=lambda: [list(pt) for pt in DEFAULT_CORNERS_NORM]
    )
    size_x: float = 2.0
    size_y: float = 2.0
    size_z: float = 2.0
    mode: str = "rigid"  # "rigid" | "3d_lock" | "free_8"
    show_overlay: bool = True
    rigid: Optional[dict] = None

    def to_dict(self) -> dict:
        d = {
            "enabled": bool(self.enabled),
            "corners_norm": [[round(float(x), 5), round(float(y), 5)] for x, y in self.corners_norm],
            "size_x": round(float(self.size_x), 3),
            "size_y": round(float(self.size_y), 3),
            "size_z": round(float(self.size_z), 3),
            "mode": str(self.mode),
            "show_overlay": bool(self.show_overlay),
        }
        if self.rigid is not None:
            d["rigid"] = self.rigid
        return d

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> Optional["CubeCalibration"]:
        if not data:
            return None
        corners = data.get("corners_norm")
        if not corners or len(corners) != 8:
            return None
        sx = max(0.1, float(data.get("size_x", 2.0)))
        sy = max(0.1, float(data.get("size_y", sx)))
        sz = max(0.1, float(data.get("size_z", sx)))
        return cls(
            enabled=bool(data.get("enabled", True)),
            corners_norm=[[float(p[0]), float(p[1])] for p in corners],
            size_x=sx,
            size_y=sy,
            size_z=sz,
            mode=str(data.get("mode", "rigid")),
            show_overlay=bool(data.get("show_overlay", True)),
            rigid=data.get("rigid"),
        )


class SolvedCalibration:
    """Solved 3D pinhole projection for a specific frame resolution (W, H)."""

    def __init__(
        self,
        width: int,
        height: int,
        K: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
        reproj_err: float,
        cfg: CubeCalibration,
        swapped: bool = False,
        roll_deg: float = 0.0,
    ):
        self.width = width
        self.height = height
        self.K = K
        self.K_inv = np.linalg.inv(K)
        self.R = R
        self.R_T = R.T
        self.t = t.reshape(3)
        self.rvec = rvec
        self.tvec = tvec
        self.cam_pos_world = (-self.R_T @ self.t).reshape(3)
        self.reproj_err = reproj_err
        self.cfg = cfg
        self.swapped = swapped
        self.roll_deg = roll_deg
        self.eff_sx = cfg.size_y if swapped else cfg.size_x
        self.eff_sy = cfg.size_x if swapped else cfg.size_y

        # Precompute overlay geometry at this resolution for zero-cost HUD rendering
        self.overlay_corners = self._project_cube_corners()
        self.overlay_axes = self._project_axes()
        self.overlay_grid = self._project_floor_grid(divisions=4)

    def _project_cube_corners(self) -> List[Tuple[int, int]]:
        sx, sy, sz = self.eff_sx, self.eff_sy, self.cfg.size_z
        pts3d = np.array(
            [
                [0.0, 0.0, 0.0],
                [sx, 0.0, 0.0],
                [sx, sy, 0.0],
                [0.0, sy, 0.0],
                [0.0, 0.0, sz],
                [sx, 0.0, sz],
                [sx, sy, sz],
                [0.0, sy, sz],
            ],
            dtype=np.float64,
        )
        proj, _ = cv2.projectPoints(pts3d, self.rvec, self.tvec, self.K, None)
        proj = proj.reshape(-1, 2)
        pts = [(int(round(p[0])), int(round(p[1]))) for p in proj]
        if self.swapped:
            pts = [pts[i] for i in (0, 3, 2, 1, 4, 7, 6, 5)]
        return pts

    def _project_axes(self) -> dict:
        axis_len = min(self.eff_sx, self.eff_sy, self.cfg.size_z) * 0.55
        pts3d = np.array(
            [
                [0.0, 0.0, 0.0],
                [axis_len, 0.0, 0.0],
                [0.0, axis_len, 0.0],
                [0.0, 0.0, axis_len],
            ],
            dtype=np.float64,
        )
        proj, _ = cv2.projectPoints(pts3d, self.rvec, self.tvec, self.K, None)
        p = [(int(round(pt[0])), int(round(pt[1]))) for pt in proj.reshape(-1, 2)]
        if self.swapped:
            return {"origin": p[0], "x": p[2], "y": p[1], "z": p[3]}
        return {"origin": p[0], "x": p[1], "y": p[2], "z": p[3]}

    def _project_floor_grid(self, divisions: int = 4) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        sx, sy = self.eff_sx, self.eff_sy
        lines_3d = []
        for i in range(1, divisions):
            frac = i / divisions
            lines_3d.append(([frac * sx, 0.0, 0.0], [frac * sx, sy, 0.0]))
            lines_3d.append(([0.0, frac * sy, 0.0], [sx, frac * sy, 0.0]))
        if not lines_3d:
            return []
        flat = np.array([pt for seg in lines_3d for pt in seg], dtype=np.float64)
        proj, _ = cv2.projectPoints(flat, self.rvec, self.tvec, self.K, None)
        proj = proj.reshape(-1, 2)
        segs = []
        for idx in range(0, len(proj), 2):
            p1 = (int(round(proj[idx][0])), int(round(proj[idx][1])))
            p2 = (int(round(proj[idx + 1][0])), int(round(proj[idx + 1][1])))
            segs.append((p1, p2))
        return segs

    def project_point(self, x: float, y: float, z: float) -> Optional[Tuple[float, float]]:
        p_cam = self.R @ np.array([x, y, z], dtype=np.float64) + self.t
        if p_cam[2] <= 0.05:
            return None
        p_img = self.K @ p_cam
        return (float(p_img[0] / p_img[2]), float(p_img[1] / p_img[2]))

    def pixel_to_floor(self, u: float, v: float) -> Optional[Tuple[float, float]]:
        """Intersects camera ray through (u, v) with the calibrated ground plane Z = 0."""
        d_cam = self.K_inv @ np.array([u, v, 1.0], dtype=np.float64)
        d_world = self.R_T @ d_cam
        dz = float(d_world[2])
        if abs(dz) < 1e-6:
            return None
        lam = -float(self.cam_pos_world[2]) / dz
        if lam <= 0.05 or lam > 250.0:
            return None
        pt_world = self.cam_pos_world + lam * d_world
        return (float(pt_world[0]), float(pt_world[1]))

    def local_up_and_height(
        self, foot_u: float, foot_v: float, ref_person_m: float = 1.70
    ) -> Optional[Tuple[float, float, float, float, float]]:
        """Returns (floor_x, floor_y, up_dx, up_dy, expected_px_h) at a foot pixel."""
        floor_xy = self.pixel_to_floor(foot_u, foot_v)
        if floor_xy is None:
            return None
        fx, fy = floor_xy
        p_bot = self.project_point(fx, fy, 0.0)
        p_top = self.project_point(fx, fy, ref_person_m)
        if p_bot is None or p_top is None:
            return None

        dx = p_top[0] - p_bot[0]
        dy = p_top[1] - p_bot[1]
        px_h = math.hypot(dx, dy)
        if px_h < 12.0:
            return None
        return (fx, fy, dx / px_h, dy / px_h, px_h)


def _pose_from_floor_homography(
    img_floor_pts: np.ndarray, sx: float, sy: float, cx: float, cy: float, width: int
) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """Decompose 4 floor corners into initial (f_est, rvec, tvec) with +Z pointing up."""
    src = np.array([[0.0, 0.0], [sx, 0.0], [sx, sy], [0.0, sy]], dtype=np.float64)
    H_mat, _ = cv2.findHomography(src, img_floor_pts.astype(np.float64))
    if H_mat is None:
        return None

    h1, h2, h3 = H_mat[:, 0], H_mat[:, 1], H_mat[:, 2]
    u1, v1, w1 = h1[0] - cx * h1[2], h1[1] - cy * h1[2], h1[2]
    u2, v2, w2 = h2[0] - cx * h2[2], h2[1] - cy * h2[2], h2[2]
    num = -(u1 * u2 + v1 * v2)
    den = w1 * w2
    if abs(den) > 1e-9 and (num / den) > 0:
        f_est = math.sqrt(num / den)
    else:
        f_est = 0.78 * width
    f_est = float(np.clip(f_est, 0.42 * width, 1.8 * width))

    K = np.array([[f_est, 0.0, cx], [0.0, f_est, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)
    r1_raw = K_inv @ h1
    r2_raw = K_inv @ h2
    t_raw = K_inv @ h3
    s1 = float(np.linalg.norm(r1_raw))
    s2 = float(np.linalg.norm(r2_raw))
    if s1 < 1e-8 or s2 < 1e-8:
        return None
    scale = (s1 + s2) * 0.5
    r1 = r1_raw / s1
    r2 = r2_raw / s2
    r2 = r2 - np.dot(r1, r2) * r1
    n2 = float(np.linalg.norm(r2))
    if n2 < 1e-8:
        return None
    r2 /= n2
    r3 = np.cross(r1, r2)
    t = t_raw / scale
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
        r3 = np.cross(r1, r2)

    # Ensure +Z points upward in image relative to floor
    p_up = K @ (t + r3)
    p_dn = K @ (t - r3)
    if p_up[2] > 1e-4 and p_dn[2] > 1e-4:
        if (p_dn[1] / p_dn[2]) < (p_up[1] / p_up[2]):
            r3 = -r3
            # Keep right-handed if needed (swap/negate does not affect projection direction of Z,
            # but solvePnP prefers det(R) == +1)
            r2 = -r2

    R = np.column_stack([r1, r2, r3])
    rvec, _ = cv2.Rodrigues(R)
    return (f_est, rvec, t.reshape(3, 1))


def _solve_from_rigid(cfg: CubeCalibration, width: int, height: int) -> Optional[SolvedCalibration]:
    """Builds exact analytical (K, R, t) directly from Rigid Mirror Cube parameters."""
    r = cfg.rigid
    if not r:
        return None
    try:
        ar = width / float(height)
        cx, cy = width * 0.5, height * 0.5
        fov_deg = max(25.0, min(135.0, float(r.get("fov", 80.0))))
        f = (0.5 * width) / math.tan(math.radians(fov_deg) * 0.5)
        roll_deg = float(r.get("roll", 0.0))
        yaw_deg = float(r.get("yaw", 0.0))
        anchor_u = float(r.get("anchorU", 0.5))
        anchor_v = float(r.get("anchorV", 0.65))
        cam_dist = max(0.5, float(r.get("camDist", 7.0)))
        pitch_deg = max(5.0, min(76.0, float(r.get("pitch", 42.0))))

        roll = math.radians(roll_deg)
        yaw = math.radians(yaw_deg)
        dx_a = (anchor_u - 0.5) * width
        dy_a = (anchor_v - 0.5) * height
        cos_r, sin_r = math.cos(roll), math.sin(roll)
        dy_unrolled = -sin_r * dx_a + cos_r * dy_a
        ray_pitch_offset = math.atan2(dy_unrolled, f)
        cam_pitch = math.radians(pitch_deg) - ray_pitch_offset

        zc = np.array([0.0, math.cos(cam_pitch), -math.sin(cam_pitch)], dtype=np.float64)
        xc0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        yc0 = np.cross(zc, xc0)
        xc = cos_r * xc0 + sin_r * yc0
        yc = -sin_r * xc0 + cos_r * yc0
        R_cam = np.vstack([xc, yc, zc])

        ray_c = np.array([dx_a / f, dy_a / f, 1.0], dtype=np.float64)
        ray_w = R_cam.T @ ray_c
        ray_len = float(np.linalg.norm(ray_c))
        H_cam = max(0.25, float(-ray_w[2]) * (cam_dist / ray_len))
        if abs(ray_w[2]) < 1e-6:
            return None
        lam = -H_cam / float(ray_w[2])
        fc = np.array([ray_w[0] * lam, ray_w[1] * lam, 0.0], dtype=np.float64)

        # Rotate world X/Y around Z by yaw and place cube origin (0,0,0) at corner F0 (-hx,-hy)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[cos_y, -sin_y, 0.0], [sin_y, cos_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = R_cam @ Rz
        hx, hy = cfg.size_x * 0.5, cfg.size_y * 0.5
        origin_world = fc + Rz @ np.array([-hx, -hy, 0.0], dtype=np.float64)
        cam_pos = np.array([0.0, 0.0, H_cam], dtype=np.float64)
        t = R_cam @ (origin_world - cam_pos)

        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        rvec, _ = cv2.Rodrigues(R)
        tvec = t.reshape(3, 1)

        sx, sy, sz = cfg.size_x, cfg.size_y, cfg.size_z
        obj_pts = np.array(
            [[0,0,0],[sx,0,0],[sx,sy,0],[0,sy,0],[0,0,sz],[sx,0,sz],[sx,sy,sz],[0,sy,sz]],
            dtype=np.float64,
        )
        img_pts = np.array([[p[0] * width, p[1] * height] for p in cfg.corners_norm], dtype=np.float64)
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, None)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
        return SolvedCalibration(width, height, K, R, t, rvec, tvec, err, cfg, swapped=False, roll_deg=roll_deg)
    except Exception:
        return None


def solve_cube_calibration(cfg: CubeCalibration, width: int, height: int) -> Optional[SolvedCalibration]:
    """Solves best-fit 3D camera intrinsics & extrinsics for the given frame size."""
    if not cfg or not cfg.enabled or len(cfg.corners_norm) != 8 or width <= 0 or height <= 0:
        return None

    if cfg.mode == "rigid" and cfg.rigid:
        rigid_sol = _solve_from_rigid(cfg, width, height)
        if rigid_sol is not None:
            return rigid_sol

    sx, sy, sz = cfg.size_x, cfg.size_y, cfg.size_z
    obj_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [sx, 0.0, 0.0],
            [sx, sy, 0.0],
            [0.0, sy, 0.0],
            [0.0, 0.0, sz],
            [sx, 0.0, sz],
            [sx, sy, sz],
            [0.0, sy, sz],
        ],
        dtype=np.float64,
    )
    img_pts_orig = np.array(
        [[p[0] * width, p[1] * height] for p in cfg.corners_norm], dtype=np.float64
    )

    # Check 2D winding of floor quad (F0->F1 vs F0->F3 in screen coords, y-down).
    # Negative cross product => right-handed Z-up; positive => swap X/Y axes internally.
    v1 = img_pts_orig[1] - img_pts_orig[0]
    v2 = img_pts_orig[3] - img_pts_orig[0]
    swapped = bool((v1[0] * v2[1] - v1[1] * v2[0]) > 0)
    if swapped:
        img_pts = img_pts_orig[[0, 3, 2, 1, 4, 7, 6, 5]]
        obj_pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [sy, 0.0, 0.0],
                [sy, sx, 0.0],
                [0.0, sx, 0.0],
                [0.0, 0.0, sz],
                [sy, 0.0, sz],
                [sy, sx, sz],
                [0.0, sx, sz],
            ],
            dtype=np.float64,
        )
        eff_sx, eff_sy = sy, sx
    else:
        img_pts = img_pts_orig
        eff_sx, eff_sy = sx, sy

    cx, cy = width * 0.5, height * 0.5
    candidates_f = list(np.linspace(0.45 * width, 1.45 * width, 19))

    floor_guess = _pose_from_floor_homography(img_pts[:4], eff_sx, eff_sy, cx, cy, width)
    if floor_guess is not None:
        candidates_f.append(floor_guess[0])

    best_score = 1e12
    best_solution = None

    for f in candidates_f:
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        trials = []
        # Trial 1: EPNP initialization + iterative refinement
        try:
            ok, rv, tv = cv2.solvePnP(obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_EPNP)
            if ok:
                ok2, rv2, tv2 = cv2.solvePnP(
                    obj_pts, img_pts, K, None, rvec=rv, tvec=tv, useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok2:
                    trials.append((rv2, tv2))
                else:
                    trials.append((rv, tv))
        except Exception:
            pass

        # Trial 2: Floor-homography initialization + iterative refinement
        if floor_guess is not None:
            try:
                ok3, rv3, tv3 = cv2.solvePnP(
                    obj_pts, img_pts, K, None,
                    rvec=floor_guess[1].copy(), tvec=floor_guess[2].copy(),
                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok3:
                    trials.append((rv3, tv3))
            except Exception:
                pass

        for rv, tv in trials:
            R, _ = cv2.Rodrigues(rv)
            t = tv.reshape(3)
            # Check all floor corners are in front of the camera
            floor_cam = (R @ obj_pts[:4].T).T + t
            if np.any(floor_cam[:, 2] <= 0.1):
                continue

            # Check camera is above floor (positive Z in world coords) or +Z points up
            cam_world = -R.T @ t
            p0 = K @ (R @ np.array([0.0, 0.0, 0.0]) + t)
            pz = K @ (R @ np.array([0.0, 0.0, sz]) + t)
            if p0[2] <= 0.05 or pz[2] <= 0.05:
                continue
            # Top corner should project higher on screen (smaller y) than floor corner
            if (pz[1] / pz[2]) >= (p0[1] / p0[2]):
                continue
            if cam_world[2] < -0.5:
                continue

            proj, _ = cv2.projectPoints(obj_pts, rv, tv, K, None)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
            if err < best_score:
                best_score = err
                best_solution = (K, R, t, rv, tv, err)

    if best_solution is None:
        return None

    K, R, t, rv, tv, err = best_solution
    return SolvedCalibration(width, height, K, R, t, rv, tv, err, cfg, swapped=swapped)


class CalibrationCache:
    """Thread-safe per-resolution cache of SolvedCalibration."""

    def __init__(self, cfg: Optional[CubeCalibration] = None):
        self._lock = threading.Lock()
        self._cfg: Optional[CubeCalibration] = cfg
        self._by_res: Dict[Tuple[int, int], Optional[SolvedCalibration]] = {}

    def set_config(self, cfg: Optional[CubeCalibration]):
        with self._lock:
            self._cfg = cfg
            self._by_res.clear()

    def get_config(self) -> Optional[CubeCalibration]:
        with self._lock:
            return self._cfg

    def get_solved(self, width: int, height: int) -> Optional[SolvedCalibration]:
        with self._lock:
            cfg = self._cfg
            if cfg is None or not cfg.enabled:
                return None
            key = (int(width), int(height))
            if key in self._by_res:
                return self._by_res[key]
        solved = solve_cube_calibration(cfg, width, height)
        with self._lock:
            if self._cfg is cfg:
                self._by_res[key] = solved
        return solved
