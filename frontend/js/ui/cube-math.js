// 3D reference-cube geometry for Fall Guard calibration (ported unchanged from the classic UI).
// Coordinates are normalised to the video frame (u, v in 0..1); `ar` is the frame aspect ratio.

export const DEFAULT_CUBE_CORNERS = [
  [0.3582, 0.7327], [0.6418, 0.7327], [0.6023, 0.4912], [0.3977, 0.4912],
  [0.3193, 0.2348], [0.6807, 0.2348], [0.6210, 0.1134], [0.3790, 0.1134],
];

export function defaultRigidState() {
  return { pitch: 42, roll: 0, fov: 80, anchorU: 0.5, anchorV: 0.65, yaw: 0, camDist: 7.0, aspect_lock: true };
}

export function cloneCalibration(cal, fromSaved = false) {
  const base = defaultRigidState();
  return {
    enabled: cal.enabled !== false,
    corners_norm: (cal.corners_norm || DEFAULT_CUBE_CORNERS).map((p) => [p[0], p[1]]),
    size_x: Number(cal.size_x || 2.0),
    size_y: Number(cal.size_y || 2.0),
    size_z: Number(cal.size_z || 2.0),
    mode: cal.mode || 'rigid',
    show_overlay: cal.show_overlay === true,
    rigid: cal.rigid ? { ...base, ...cal.rigid } : base,
    status_text: fromSaved ? 'Saved' : 'Draft',
  };
}

export function freshCalibration(ar) {
  const cal = cloneCalibration({
    enabled: true, corners_norm: DEFAULT_CUBE_CORNERS, size_x: 2, size_y: 2, size_z: 2,
    mode: 'rigid', show_overlay: false, rigid: defaultRigidState(),
  });
  applyRigidProjection(cal, ar);
  return cal;
}

// Rigid 3D cube solver: always preserves the exact X:Y:Z ratio and parallel opposite faces.
export function solveRigidCube(cal, ar) {
  const r = cal.rigid || defaultRigidState();
  const cx = ar * 0.5, cy = 0.5;
  const fovRad = (Math.max(25, Math.min(135, r.fov)) * Math.PI) / 180.0;
  const f = (0.5 * ar) / Math.tan(fovRad * 0.5);
  const roll = ((r.roll || 0) * Math.PI) / 180.0;
  const yaw = ((r.yaw || 0) * Math.PI) / 180.0;

  // Pitch relative to the cube's anchor ray, so 5..76 degrees works anywhere on screen.
  const dxA = r.anchorU * ar - cx;
  const dyA = r.anchorV - cy;
  const cosR = Math.cos(roll), sinR = Math.sin(roll);
  const dyUnrolled = -sinR * dxA + cosR * dyA;
  const rayPitchOffset = Math.atan2(dyUnrolled, f);
  const targetCubePitch = (Math.max(5, Math.min(76, r.pitch)) * Math.PI) / 180.0;
  const camPitch = targetCubePitch - rayPitchOffset;

  const zc = [0, Math.cos(camPitch), -Math.sin(camPitch)];
  const xc0 = [1, 0, 0];
  const yc0 = [
    zc[1] * xc0[2] - zc[2] * xc0[1],
    zc[2] * xc0[0] - zc[0] * xc0[2],
    zc[0] * xc0[1] - zc[1] * xc0[0],
  ];
  const xc = [cosR * xc0[0] + sinR * yc0[0], cosR * xc0[1] + sinR * yc0[1], cosR * xc0[2] + sinR * yc0[2]];
  const yc = [-sinR * xc0[0] + cosR * yc0[0], -sinR * xc0[1] + cosR * yc0[1], -sinR * xc0[2] + cosR * yc0[2]];
  const R = [xc, yc, zc];

  const toWorld = (v) => [
    R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
    R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
    R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2],
  ];

  const rayAnchorC = [dxA / f, dyA / f, 1.0];
  const rayAnchorW = toWorld(rayAnchorC);
  const rayAnchorLen = Math.hypot(rayAnchorC[0], rayAnchorC[1], rayAnchorC[2]);
  const Hcam = Math.max(0.25, -rayAnchorW[2] * (Math.max(0.5, r.camDist) / rayAnchorLen));

  const rayToFloor = (uNorm, vNorm) => {
    const rayW = toWorld([(uNorm * ar - cx) / f, (vNorm - cy) / f, 1.0]);
    if (rayW[2] >= -0.03) return null;
    const lam = -Hcam / rayW[2];
    return [rayW[0] * lam, rayW[1] * lam];
  };

  let fc = rayToFloor(r.anchorU, r.anchorV);
  if (!fc) fc = [0, Hcam / Math.tan(targetCubePitch)];

  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const sx = cal.size_x, sy = cal.size_y, sz = cal.size_z;
  const hx = sx * 0.5, hy = sy * 0.5;

  const projectLocal = (lx, ly, lz) => {
    const wx = fc[0] + lx * cosY - ly * sinY;
    const wy = fc[1] + lx * sinY + ly * cosY;
    const wz = lz - Hcam;
    const pc = [
      R[0][0] * wx + R[0][1] * wy + R[0][2] * wz,
      R[1][0] * wx + R[1][1] * wy + R[1][2] * wz,
      R[2][0] * wx + R[2][1] * wy + R[2][2] * wz,
    ];
    if (pc[2] <= 0.05) return null;
    return [((f * pc[0]) / pc[2] + cx) / ar, (f * pc[1]) / pc[2] + cy];
  };

  const corners = [
    projectLocal(-hx, -hy, 0), projectLocal(hx, -hy, 0), projectLocal(hx, hy, 0), projectLocal(-hx, hy, 0),
    projectLocal(-hx, -hy, sz), projectLocal(hx, -hy, sz), projectLocal(hx, hy, sz), projectLocal(-hx, hy, sz),
  ];
  if (corners.some((c) => !c)) return null;

  const grid = [];
  for (let i = 1; i <= 3; i++) {
    const t = -0.5 + i / 4;
    const a1 = projectLocal(t * sx, -hy, 0), b1 = projectLocal(t * sx, hy, 0);
    const a2 = projectLocal(-hx, t * sy, 0), b2 = projectLocal(hx, t * sy, 0);
    if (a1 && b1) grid.push([a1, b1]);
    if (a2 && b2) grid.push([a2, b2]);
  }

  const axLen = Math.min(sx, sy, sz) * 0.55;
  const axes = {
    origin: projectLocal(-hx, -hy, 0),
    x: projectLocal(-hx + axLen, -hy, 0),
    y: projectLocal(-hx, -hy + axLen, 0),
    z: projectLocal(-hx, -hy, axLen),
  };
  const pBot = projectLocal(0, 0, 0);
  const pTop = projectLocal(0, 0, 1.7);
  return { corners, grid, axes, person: pBot && pTop ? [pBot, pTop] : null, fc, rayToFloor, projectLocal };
}

export function applyRigidProjection(cal, ar) {
  const sol = solveRigidCube(cal, ar);
  if (!sol) return null;
  cal.corners_norm = sol.corners;
  return sol;
}

export function dragRigidCorner(cal, idx, targetU, targetV, ar, origRigid, origSizeZ) {
  const r = cal.rigid;
  r.yaw = origRigid.yaw;
  r.camDist = origRigid.camDist;
  cal.size_z = origSizeZ;

  const baseSol = solveRigidCube(cal, ar);
  if (!baseSol) return;

  if (idx < 4) {
    // Floor corner: back-project onto Z=0 -> yaw & camera distance, mirroring all four sides
    const hit = baseSol.rayToFloor(targetU, targetV);
    if (!hit) return;
    const dx = hit[0] - baseSol.fc[0];
    const dy = hit[1] - baseSol.fc[1];
    const rCursor = Math.hypot(dx, dy);
    if (rCursor < 0.05) return;

    const hx = cal.size_x * 0.5, hy = cal.size_y * 0.5;
    const signs = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]];
    const baseAngle = Math.atan2(signs[idx][1], signs[idx][0]);
    const newYaw = ((Math.atan2(dy, dx) - baseAngle) * 180.0) / Math.PI;
    const rBase = Math.hypot(hx, hy);
    const newDist = Math.max(1.2, Math.min(35.0, origRigid.camDist * (rBase / rCursor)));
    r.yaw = Number(newYaw.toFixed(1));
    r.camDist = Number(newDist.toFixed(3));

    // One perspective refinement step so the corner lands under the cursor
    const refSol = solveRigidCube(cal, ar);
    if (refSol) {
      const pGot = refSol.corners[idx];
      const pCen = refSol.rayToFloor(r.anchorU, r.anchorV) ? [r.anchorU, r.anchorV] : [0.5, 0.65];
      const dGot = Math.hypot((pGot[0] - pCen[0]) * ar, pGot[1] - pCen[1]);
      const dWant = Math.hypot((targetU - pCen[0]) * ar, targetV - pCen[1]);
      if (dGot > 0.01 && dWant > 0.01) {
        r.camDist = Number(Math.max(1.2, Math.min(35.0, newDist * (dGot / dWant))).toFixed(3));
      }
    }
    applyRigidProjection(cal, ar);
  } else {
    // Top corner: uniform scale (aspect lock) or height only
    const floorIdx = idx - 4;
    const pBot = baseSol.corners[floorIdx];
    const pTop = baseSol.corners[idx];
    const vx = (pTop[0] - pBot[0]) * ar, vy = pTop[1] - pBot[1];
    const vLen = Math.hypot(vx, vy);
    if (vLen < 0.01) return;
    const tx = (targetU - pBot[0]) * ar, ty = targetV - pBot[1];
    const projFrac = Math.max(0.12, Math.min(4.0, (tx * vx + ty * vy) / (vLen * vLen)));
    if (r.aspect_lock) {
      r.camDist = Number(Math.max(1.2, Math.min(35.0, origRigid.camDist / projFrac)).toFixed(3));
    } else {
      cal.size_z = Number(Math.max(0.15, Math.min(12.0, origSizeZ * projFrac)).toFixed(2));
    }
    applyRigidProjection(cal, ar);
  }
}

export function scaleCube(cal, factor, ar) {
  if (cal.mode === 'rigid') {
    cal.rigid.camDist = Number(Math.max(1.2, Math.min(35.0, cal.rigid.camDist / factor)).toFixed(3));
    applyRigidProjection(cal, ar);
    return;
  }
  let cx = 0, cy = 0;
  for (let i = 0; i < 4; i++) {
    cx += cal.corners_norm[i][0];
    cy += cal.corners_norm[i][1];
  }
  cx *= 0.25;
  cy *= 0.25;
  for (let i = 0; i < 8; i++) {
    cal.corners_norm[i] = [
      Math.max(0.005, Math.min(0.995, cx + (cal.corners_norm[i][0] - cx) * factor)),
      Math.max(0.005, Math.min(0.995, cy + (cal.corners_norm[i][1] - cy) * factor)),
    ];
  }
}
