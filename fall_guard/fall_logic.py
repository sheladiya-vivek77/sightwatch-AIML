"""Per-person fall state machine.

    NORMAL --(fast drop, from a trusted standing baseline)--> FALLING
    FALLING --(lying posture: >= 2 of 3 cues)--> DOWN      [WARNING possible_fall]
    DOWN --(still lying after confirm_secs)--> ALERT --(critical_secs)--> CRITICAL
    DOWN --(back upright)--> NORMAL

Rules that keep false alarms down
---------------------------------
1. ARMED ONLY WITH A BASELINE. A person is evaluated only after we saw them standing or sitting
   upright with the FULL body visible (features.valid) for >= min_baseline_secs. Seated-at-a-desk
   webcam views, people at the frame edge and people already on the floor never arm.
2. DROP, MEASURED ROBUSTLY. Medians of the shoulder height and the box top at the start and the
   end of a short window (not "current minus the noisy minimum"); BOTH must drop, in units of the
   person's own standing height.
3. LYING NEEDS TWO INDEPENDENT CUES out of: torso angle, box aspect ratio, box-height collapse.
   Bending/leaning over gives one cue at most.
4. CONFIRMATION. ALERT only if the lying posture still holds over the last confirm_window_secs.
5. Everything is time-based, so frame rate does not matter.
6. If the tracker changes a person's ID mid-fall, state is handed over.
"""
from __future__ import annotations

import logging
import math
import statistics as stats
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .config import FallCfg
from .features import PoseFeatures

log = logging.getLogger(__name__)


class State(str, Enum):
    NORMAL = "normal"
    FALLING = "falling"
    DOWN = "down"


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ALERT = "alert"
    CRITICAL = "critical"


@dataclass
class FallEvent:
    kind: str
    severity: Severity
    track_id: int
    ts: float
    details: dict = field(default_factory=dict)
    camera_id: str = ""


def lying_cues(s: PoseFeatures, ref_h: float, cfg: FallCfg) -> int:
    """How many independent cues say 'lying on the ground' (0-3)."""
    c = 0
    if s.torso_angle is not None and s.torso_angle >= cfg.horizontal_angle:
        hip_elev = ((s.box[3] - s.hip_y) / ref_h) if (s.hip_y is not None and ref_h > 0) else None
        if hip_elev is None or hip_elev <= 0.45:
            c += 1
    if s.aspect >= cfg.lying_aspect:
        c += 1
    if s.calibrated and s.norm_height is not None:
        if s.norm_height <= cfg.collapse_ratio:
            c += 1
    elif ref_h > 0 and s.height / ref_h <= cfg.collapse_ratio:
        c += 1
    return c


def is_upright_baseline(s: PoseFeatures, cfg: FallCfg) -> bool:
    if not s.valid or s.torso_angle is None or s.torso_angle >= cfg.upright_angle:
        return False
    if s.calibrated and s.norm_height is not None:
        # On overhead views, standing walkers can appear wider (~1.05 aspect) while still tall in 3D
        return s.norm_height >= 0.68 and s.aspect < max(cfg.upright_aspect, 1.15)
    return s.aspect < cfg.upright_aspect


def _med(vals):
    return stats.median(vals) if vals else None


class TrackFallState:
    def __init__(self, track_id: int, cfg: FallCfg):
        self.track_id, self.cfg = track_id, cfg
        self.hist: deque[PoseFeatures] = deque()
        self.state = State.NORMAL
        self.last: Optional[PoseFeatures] = None
        self.last_seen = -math.inf
        self.ref_h = 0.0                 # standing height captured at onset
        self.standing_max_h = 0.0
        self.t_onset: Optional[float] = None
        self.t_down: Optional[float] = None
        self.max_angle = 0.0
        self.onset_drop = 0.0
        self.lying_streak = 0
        self.alerted = self.critical = False
        self.cooldown_until = -math.inf
        self.dbg: dict = {"armed": False, "drop": 0.0, "rise": 0.0, "cues": 0}

    # ---------- public ----------
    def update(self, f: PoseFeatures) -> list[FallEvent]:
        self.hist.append(f)
        self.last, self.last_seen = f, f.ts
        cutoff = f.ts - self.cfg.history_secs
        while self.hist and self.hist[0].ts < cutoff:
            self.hist.popleft()
        return self._step(f.ts, fresh=True)

    def tick(self, now: float) -> list[FallEvent]:
        return [] if self.state is State.NORMAL else self._step(now, fresh=False)

    def is_stale(self, now: float) -> bool:
        limit = self.cfg.lost_down_secs if self.state is State.DOWN else self.cfg.lost_track_secs
        return now - self.last_seen > limit

    @property
    def armed(self) -> bool:
        return bool(self.dbg.get("armed"))

    def label(self) -> str:
        if self.state is State.DOWN:
            tag = "CRITICAL" if self.critical else "ALERT" if self.alerted else "DOWN"
            return f"{tag} {self.last_seen - (self.t_down or 0):.0f}s"
        if self.state is State.FALLING:
            return "FALLING"
        return "" if self.armed else "not armed"

    # ---------- internals ----------
    def _recent(self, secs: float):
        end = self.last.ts
        return [s for s in self.hist if end - s.ts <= secs]

    def _motion(self) -> Optional[tuple[float, float, float, float]]:
        """(drop, tilt rise, standing height, velocity) or None when there is no trusted baseline."""
        cfg, end = self.cfg, self.last.ts
        for window in (0.8, 1.2, 1.6, cfg.drop_window_secs):
            start = end - window
            before = [s for s in self.hist if start <= s.ts <= start + cfg.slice_secs]
            now = [s for s in self.hist if s.ts >= end - cfg.slice_secs]
            if len(before) < 2 or len(now) < 2:
                continue
            up = [s for s in before if is_upright_baseline(s, cfg)]
            if len(up) < 2:
                continue
            base = [s for s in self.hist if s.ts <= start + cfg.slice_secs and is_upright_baseline(s, cfg)]
            if len(base) < 2 or (base[-1].ts - base[0].ts) < cfg.min_baseline_secs:
                continue

            ref = _med([s.height for s in up])

            # Perspective-corrected 3D drop when calibration cube is active
            cal_b = [s for s in before if s.calibrated and s.norm_height is not None]
            cal_n = [s for s in now if s.calibrated and s.norm_height is not None]
            if cal_b and cal_n:
                nh_b = _med([s.norm_height for s in cal_b])
                nh_n = _med([s.norm_height for s in cal_n])
                d_norm = (nh_b - nh_n) / max(nh_b, 0.5)
                sh_eb = [s.sh_elev_norm for s in cal_b if s.sh_elev_norm is not None]
                sh_en = [s.sh_elev_norm for s in cal_n if s.sh_elev_norm is not None]
                if sh_eb and sh_en:
                    eb_med = _med(sh_eb)
                    en_med = _med(sh_en)
                    d_sh = (eb_med - en_med) / max(eb_med, 0.4)
                    effective_drop = max(d_norm, d_sh)
                else:
                    effective_drop = d_norm
            else:
                d_top = (_med([s.box[1] for s in now]) - _med([s.box[1] for s in before])) / ref
                sh_b = [s.sh_y for s in before if s.sh_y is not None]
                sh_n = [s.sh_y for s in now if s.sh_y is not None]
                drop = d_top
                if sh_b and sh_n:
                    drop = min(d_top, (_med(sh_n) - _med(sh_b)) / ref)

                # Height collapse calculation (vital for 45-degree overhead and backward/lateral falls)
                h_before = _med([s.height for s in before])
                h_now = _med([s.height for s in now])
                d_height = (h_before - h_now) / ref if ref > 0 else 0.0

                effective_drop = max(drop, d_height)

            a_b = [s.torso_angle for s in before if s.torso_angle is not None]
            a_n = [s.torso_angle for s in now if s.torso_angle is not None]
            rise = (_med(a_n) - _med(a_b)) if a_b and a_n else 0.0
            dt = max(end - start, 0.1)
            vel = effective_drop / dt
            return effective_drop, rise, ref, vel
        return None

    def _lying_vote(self, secs: float) -> bool:
        recent = self._recent(secs)
        return bool(recent) and sum(lying_cues(s, self.ref_h, self.cfg) >= 2 for s in recent) > len(recent) / 2

    def _upright_vote(self) -> bool:
        recent = self._recent(self.cfg.posture_window_secs)
        return bool(recent) and sum(lying_cues(s, self.ref_h, self.cfg) == 0 for s in recent) > len(recent) / 2

    def _reset(self, now: float) -> None:
        self.state = State.NORMAL
        self.t_onset = self.t_down = None
        self.alerted = self.critical = False
        self.max_angle = 0.0
        self.onset_drop = 0.0
        self.lying_streak = 0
        self.cooldown_until = now + self.cfg.cooldown_secs

    def _event(self, kind: str, sev: Severity, now: float) -> FallEvent:
        l = self.last
        h_ratio = (
            l.norm_height
            if (l.calibrated and l.norm_height is not None)
            else (l.height / self.ref_h if self.ref_h else None)
        )
        return FallEvent(kind, sev, self.track_id, now, {
            "stay_down_s": round(now - self.t_down, 1) if self.t_down is not None else None,
            "torso_angle": None if l.torso_angle is None else round(l.torso_angle, 1),
            "aspect": round(l.aspect, 2),
            "height_ratio": round(h_ratio, 2) if h_ratio is not None else None,
            "onset_drop": round(self.onset_drop, 2),
            "world_xy": [round(v, 2) for v in l.world_xy] if l.world_xy else None,
            "calibrated": l.calibrated,
            "box": [round(v) for v in l.box],
            "visible": (now - self.last_seen) < 0.5,
        })

    def _step(self, now: float, fresh: bool) -> list[FallEvent]:
        cfg, ev = self.cfg, []
        ref = self.ref_h or self.standing_max_h
        fh = self.last.frame_h if (self.last and self.last.frame_h) else 480.0

        if self.state is State.NORMAL:
            if fresh and self.last:
                if is_upright_baseline(self.last, cfg):
                    self.standing_max_h = max(self.standing_max_h, self.last.height)

                m = self._motion()
                self.dbg.update(armed=m is not None, drop=round(m[0], 2) if m else 0.0,
                                rise=round(m[1], 1) if m else 0.0)
                if m and now >= self.cooldown_until:
                    drop, rise, m_ref, vel = m
                    h_ratio = (
                        self.last.norm_height
                        if (self.last.calibrated and self.last.norm_height is not None)
                        else ((self.last.height / m_ref) if m_ref else 1.0)
                    )
                    ang = self.last.torso_angle or 0.0
                    clearly_walking_3d = (
                        self.last.calibrated
                        and self.last.norm_height is not None
                        and self.last.norm_height >= 0.78
                        and ang < 45.0
                    )
                    is_falling = (not clearly_walking_3d) and (
                        (drop >= cfg.combo_drop_ratio and (rise >= cfg.angle_jump_deg or ang >= cfg.horizontal_angle) and vel >= 0.15)
                        or (drop >= cfg.drop_ratio and vel >= 0.25)
                        or (drop >= 0.18 and h_ratio <= cfg.collapse_ratio and vel >= 0.15)
                    )
                    if is_falling:
                        self.state, self.t_onset = State.FALLING, now
                        self.ref_h, self.onset_drop = m_ref, drop
                        self.max_angle = max(rise, ang if ang >= cfg.horizontal_angle else 0.0)
                        self.lying_streak = 0

        elif self.state is State.FALLING:
            if fresh and self.last:
                if self.last.torso_angle is not None:
                    self.max_angle = max(self.max_angle, self.last.torso_angle)

                h_ratio = (
                    self.last.norm_height
                    if (self.last.calibrated and self.last.norm_height is not None)
                    else ((self.last.height / self.ref_h) if self.ref_h else 1.0)
                )
                c = lying_cues(self.last, self.ref_h, cfg)
                ang = self.last.torso_angle or 0.0
                clearly_walking_3d = (
                    self.last.calibrated
                    and self.last.norm_height is not None
                    and self.last.norm_height >= 0.78
                    and ang < 45.0
                )

                is_lying_landing = (not clearly_walking_3d) and (
                    (c >= 2)
                    or (c >= 1 and h_ratio <= cfg.collapse_ratio)
                    or (self.last.aspect >= cfg.lying_aspect)
                )

                if is_lying_landing:
                    self.lying_streak += 1
                    if self.lying_streak >= 2:
                        self.state, self.t_down = State.DOWN, now
                        self.alerted = self.critical = False
                        ev.append(self._event("possible_fall", Severity.WARNING, now))
                else:
                    self.lying_streak = 0

            # Occlusion check: person fell hard behind furniture / disappeared
            if now - self.last_seen > 0.20 and self.ref_h > 0:
                fell_hard = (self.onset_drop >= 0.30) or (self.onset_drop >= 0.18 and self.max_angle >= cfg.angle_jump_deg)
                if fell_hard:
                    self.state, self.t_down = State.DOWN, now
                    self.alerted = self.critical = False
                    ev.append(self._event("possible_fall", Severity.WARNING, now))
            elif now - self.t_onset > cfg.settle_secs:
                if cfg.near_fall_enabled and self.max_angle >= cfg.near_fall_angle:
                    ev.append(self._event("near_fall", Severity.WARNING, now))
                self._reset(now)

        elif self.state is State.DOWN:
            if fresh and self.last:
                self.dbg["cues"] = lying_cues(self.last, self.ref_h, cfg)
                # True standing recovery check
                if self.last.calibrated and self.last.norm_height is not None:
                    stood_up = self.last.norm_height >= 0.80
                    is_upright = (self.last.torso_angle is not None and self.last.torso_angle < 30.0) and self.last.aspect < 0.95
                else:
                    stood_up = (self.last.height / (self.ref_h or 1.0) >= 0.85) or (self.last.box[1] < 0.35 * fh)
                    is_upright = (self.last.torso_angle is not None and self.last.torso_angle < 25.0) and self.last.aspect < 0.65
                if stood_up and is_upright and self.dbg["cues"] == 0:
                    if self.alerted:
                        ev.append(self._event("fall_recovered", Severity.INFO, now))
                    self._reset(now)
                    return ev

            dur = now - self.t_down
            visible_dur = self.last_seen - self.t_down
            can_alert = (fresh and self.dbg.get("cues", 0) >= 1) or \
                        (not fresh and visible_dur >= cfg.occluded_min_visible_secs) or \
                        (dur >= cfg.confirm_secs)
            if can_alert and not self.alerted and dur >= cfg.confirm_secs:
                self.alerted = True
                ev.append(self._event("fall", Severity.ALERT, now))
            if self.alerted and not self.critical and dur >= cfg.critical_secs:
                self.critical = True
                ev.append(self._event("fall_unresponsive", Severity.CRITICAL, now))
        return ev


class FallDetector:
    """Owns the per-track states for one camera."""

    def __init__(self, cfg: FallCfg, camera_id: str = ""):
        self.cfg, self.camera_id = cfg, camera_id
        self.states: dict[int, TrackFallState] = {}

    def process(self, feats: list[PoseFeatures], now: float) -> list[FallEvent]:
        events: list[FallEvent] = []
        current = {f.track_id for f in feats}
        for f in feats:
            st = self.states.get(f.track_id)
            if st is None:
                st = self._adopt_orphan(f, current) or TrackFallState(f.track_id, self.cfg)
                self.states[f.track_id] = st
            events += st.update(f)
        for tid, st in list(self.states.items()):
            if tid in current:
                continue
            events += st.tick(now)
            if st.is_stale(now):
                del self.states[tid]
        for e in events:
            e.camera_id = self.camera_id
        return events

    def _adopt_orphan(self, f: PoseFeatures, current: set[int]) -> Optional[TrackFallState]:
        """Trackers often re-ID a person mid-fall. Re-attach the old state if it fits."""
        best, best_d = None, math.inf
        for tid, st in self.states.items():
            if tid in current or st.last is None:
                continue
            gap = f.ts - st.last_seen
            if gap < 0 or gap > self.cfg.orphan_secs:
                continue
            ref = st.ref_h or st.last.height
            if st.state is State.NORMAL and lying_cues(f, ref, self.cfg) < 1:
                continue                      # a calm new track is just a new person
            d = math.hypot(st.last.cx - f.cx, st.last.cy - f.cy)
            if d <= 1.5 * max(ref, st.last.height) and d < best_d:
                best, best_d = tid, d
        if best is None:
            return None
        st = self.states.pop(best)
        log.info("[%s] track %s re-attached to new id %s", self.camera_id, best, f.track_id)
        st.track_id = f.track_id
        return st
