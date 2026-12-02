"""State vector x_t and its text versions for the prompt and the classifier.

    x_t = [rho, sin theta, cos theta, u_{t-1} (vx, vy, w), z_lidar (16 sectors),
           mask of visible sectors (16), c_safety (4), memory h_t (6)]

The chassis blocks the rear sectors of the G4 (it is not a 360 deg sensor), so
they are reported as not visible instead of inventing a distance. A small
memory (recent progress, revisits, route hint from the on-board map) is
included because a method without a prior map cannot recognise a dead end from
the current scan alone.

.. warning::
   :func:`to_text` defines the exact text that the released language model and
   classifier were trained on. Changing it changes their inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .robot import ROBOT
from .safety import rect_dist

K = 16
SECT_W = 2 * math.pi / K
SECTOR_NAMES = ["front", "front-left-1", "front-left-2", "front-left-3", "left", "rear-left-3",
                "rear-left-2", "rear-left-1", "rear", "rear-right-1", "rear-right-2", "rear-right-3",
                "right", "front-right-3", "front-right-2", "front-right-1"]
SAFE_D = 0.30        # m from the edge of the footprint for the proximity alarm
NORM_D = 4.0


@dataclass
class Obs:
    rho: float
    theta: float
    v_prev: np.ndarray
    sectors: np.ndarray          # m (inf = free up to the range; nan = not visible)
    visible: np.ndarray          # bool (K,)
    flags: np.ndarray            # (4,) front, rear, left, right
    progress: float              # m of (Euclidean) progress over the last 5 decisions
    revisits: int
    hint_bearing: float          # rad, direction of the route on the memory (nan if none)
    hint_len: float              # m (nan if none)
    straight_blocked: bool
    last_actions: list
    t: float

    def vector(self) -> np.ndarray:
        s = np.where(self.visible, np.clip(np.nan_to_num(self.sectors, nan=NORM_D, posinf=NORM_D) / NORM_D, 0, 1), 0.0)
        hb = self.hint_bearing if np.isfinite(self.hint_bearing) else 0.0
        hl = self.hint_len if np.isfinite(self.hint_len) else 0.0
        return np.concatenate([
            [min(self.rho / 10.0, 2.0), math.sin(self.theta), math.cos(self.theta)],
            self.v_prev / np.array([ROBOT.v_max, ROBOT.vy_max, ROBOT.w_max]),
            s, self.visible.astype(float), self.flags.astype(float),
            [np.clip(self.progress, -2, 2) / 2, min(self.revisits, 20) / 20.0,
             math.sin(hb), math.cos(hb), min(hl / 20.0, 2.0), float(self.straight_blocked)],
        ]).astype(np.float32)


DIM = 3 + 3 + K + K + 4 + 6


def sectors_from_scan(scan, angles):
    sec = np.full(K, np.inf)
    vis = np.zeros(K, bool)
    idx = (np.round(angles / SECT_W).astype(int)) % K
    for k in range(K):
        m = idx == k
        vis_rays = m & (np.abs(angles) <= ROBOT.blocked_angle)
        if vis_rays.sum() >= 0.5 * m.sum():
            vis[k] = True
            r = scan[m]
            r = r[np.isfinite(r)]
            # free distance (the lidar sits 0.096 m ahead of the base centre)
            sec[k] = float(r.min()) if len(r) else np.inf
        else:
            sec[k] = np.nan
    return sec, vis


def safety_flags(pts):
    """Critical proximity (< SAFE_D from the edge of the footprint) per quadrant."""
    f = np.zeros(4, bool)
    if pts is None or len(pts) == 0:
        return f
    d = rect_dist(pts[:, 0], pts[:, 1])
    close = pts[d < SAFE_D]
    if len(close) == 0:
        return f
    a = np.arctan2(close[:, 1], close[:, 0])
    f[0] = np.any(np.abs(a) < math.pi / 4)
    f[1] = np.any(np.abs(a) > 3 * math.pi / 4)
    f[2] = np.any((a >= math.pi / 4) & (a <= 3 * math.pi / 4))
    f[3] = np.any((a <= -math.pi / 4) & (a >= -3 * math.pi / 4))
    return f


def _deg(a):
    return int(round(math.degrees(a)))


def _dir_text(a):
    d = _deg(a)
    if abs(d) <= 10:
        return "straight ahead"
    if abs(d) >= 170:
        return "directly behind"
    return f"{abs(d)} deg to the {'left' if d > 0 else 'right'}"


def to_text(o: Obs, compact=False) -> str:
    """State description for the LLM (and, in compact form, for the classifier)."""
    def fmt(k):
        if not o.visible[k]:
            return "blind"
        v = o.sectors[k]
        return ">4.0" if (not np.isfinite(v) or v > 4.0) else f"{v:.1f}"
    if compact:
        return (f"goal {o.rho:.1f}m {_dir_text(o.theta)}; front {fmt(0)} fl {fmt(2)} left {fmt(4)} "
                f"fr {fmt(14)} right {fmt(12)}; near " + ",".join(n for n, b in zip(["front", "rear", "left", "right"], o.flags) if b)
                + (f"; route {_dir_text(o.hint_bearing)}" if np.isfinite(o.hint_bearing) else ""))
    lines = []
    lines.append(f"Goal: {o.rho:.2f} m away, {_dir_text(o.theta)}.")
    lines.append(f"Previous velocity command: forward {o.v_prev[0]:+.2f} m/s, lateral {o.v_prev[1]:+.2f} m/s, turn {o.v_prev[2]:+.2f} rad/s.")
    vis = [f"{SECTOR_NAMES[k]}={fmt(k)}" for k in range(K) if o.visible[k]]
    lines.append("Free distance per lidar sector in metres (front=0 deg, sectors every 22.5 deg; the rear is a blind spot of the lidar): "
                 + ", ".join(vis) + ".")
    fl = [n for n, b in zip(["front", "rear", "left", "right"], o.flags) if b]
    lines.append("Proximity alarms (<0.30 m from the chassis): " + (", ".join(fl) if fl else "none") + ".")
    lines.append(f"Progress towards the goal over the last 5 decisions: {o.progress:+.2f} m. Times this spot was visited: {o.revisits}.")
    if np.isfinite(o.hint_bearing):
        lines.append(f"Route planner on the robot's own partial map: route of {o.hint_len:.1f} m starting {_dir_text(o.hint_bearing)}"
                     + ("; the straight line to the goal is blocked by a known obstacle." if o.straight_blocked else "."))
    else:
        lines.append("Route planner on the robot's own partial map: no route found.")
    if o.last_actions:
        lines.append("Last actions: " + ", ".join(o.last_actions[-4:]) + ".")
    return "\n".join(lines)
