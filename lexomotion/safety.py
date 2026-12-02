"""Act stage: kinematic safety filter (safety barrier) running at 20 Hz.

The robot measures 0.30 x 0.26 m and the lidar sits 0.096 m ahead of the base
centre, so a fixed distance threshold measured from the lidar would fall inside
the chassis. Instead, the filter sweeps the real footprint forward over the
braking time plus the latency,

    t_h = |v| / a_brake + tau + T_cycle + margin,

and if any future pose keeps less than ``MARGIN`` to an obstacle (G4 points
and, behind the robot where the G4 is blind, the on-board memory), the
command is scaled down; if not even the reduced command is safe, only the
rotation is allowed (when safe) or the robot stops.
"""
from __future__ import annotations

import math

import numpy as np

from .robot import ROBOT

A_BRAKE = 1.0       # m/s^2 (conservative: the base brakes at 2)
TAU = 0.06          # s, worst-case latency of the domain randomisation
MARGIN = 0.03       # m, minimum clearance from the edge of the footprint
EXTRA_T = 0.15      # s


def rect_dist(lx, ly):
    qx = np.abs(lx) - ROBOT.length / 2
    qy = np.abs(ly) - ROBOT.width / 2
    out = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    return out + np.minimum(np.maximum(qx, qy), 0)


def _min_clear_along(cmd, pts, n=6):
    vx, vy, w = cmd
    sp = math.hypot(vx, vy)
    th = sp / A_BRAKE + TAU + 0.05 + EXTRA_T
    if sp < 1e-6 and abs(w) < 1e-6:
        return float(rect_dist(pts[:, 0], pts[:, 1]).min()) if len(pts) else 9.9
    best = 9.9
    for k in range(1, n + 1):
        t = th * k / n
        # future pose at a constant body-frame velocity (first-order approximation)
        yaw = w * t
        if abs(w) > 1e-6:
            px = (vx * math.sin(yaw) + vy * (math.cos(yaw) - 1)) / w
            py = (vx * (1 - math.cos(yaw)) + vy * math.sin(yaw)) / w
        else:
            px, py = vx * t, vy * t
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = pts[:, 0] - px, pts[:, 1] - py
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        best = min(best, float(rect_dist(lx, ly).min()))
    return best


class SafetyFilter:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.interventions = 0
        self.checks = 0

    def __call__(self, cmd, pts_robot):
        """cmd = (vx, vy, w) in the body frame; pts_robot: obstacles (N, 2) in the
        robot frame. Returns the safe command and whether the filter intervened."""
        self.checks += 1
        if not self.enabled or pts_robot is None or len(pts_robot) == 0:
            return np.asarray(cmd, float), False
        pts = pts_robot[np.hypot(pts_robot[:, 0], pts_robot[:, 1]) < 1.5]
        if len(pts) == 0:
            return np.asarray(cmd, float), False
        cmd = np.asarray(cmd, float)
        if not np.any(np.abs(cmd) > 1e-9):            # stopping is always safe
            return cmd, False
        now = float(rect_dist(pts[:, 0], pts[:, 1]).min())
        def ok(c):
            m = _min_clear_along(c, pts)
            # inside the margin already, anything that does not make it worse is allowed
            return m >= MARGIN or m >= now + 1e-3
        if ok(cmd):
            return cmd, False
        self.interventions += 1
        for f in (0.5, 0.25):
            c = cmd * np.array([f, f, 1.0])
            if ok(c):
                return c, True
        # slide: remove the velocity component towards the closest obstacle
        d = rect_dist(pts[:, 0], pts[:, 1])
        k = int(np.argmin(d))
        n = pts[k] / max(np.hypot(*pts[k]), 1e-6)          # towards the obstacle
        v = cmd[:2]
        toward = float(v @ n)
        if toward > 0:
            vs = v - toward * n
            for c in (np.array([vs[0], vs[1], 0.0]), np.array([vs[0], vs[1], cmd[2]])):
                if np.hypot(*c[:2]) > 0.02 and ok(c):
                    return c, True
        c = np.array([0.0, 0.0, cmd[2]])
        if abs(cmd[2]) > 1e-6 and ok(c):
            return c, True
        # escape: move slowly away from the closest obstacle
        esc = -0.06 * n
        c = np.array([esc[0], float(np.clip(esc[1], -0.2, 0.2)), 0.0])
        if ok(c):
            return c, True
        return np.zeros(3), True


# ---------------------------------------------------------------------------
# v2: filter with velocity estimates of moving obstacles (tested on validation
# episodes, not used in the paper; enable with ``--safety-dyn``).
# v1 assumes a static world between scans; with pedestrians at 0.3-0.8 m/s that
# is not enough. The tracker groups the G4 points into segments (range jumps
# > 0.15 m), keeps the person-sized ones (< 0.8 m), associates their centroids
# (world frame) across scans and estimates their velocity (exponential
# average). Those moving faster than 0.2 m/s are projected at constant velocity
# over a 1 s horizon, and the footprint sweep is checked against their future
# positions.
# ---------------------------------------------------------------------------
DYN_HORIZON = 1.0
DYN_MARGIN = 0.08
DYN_SPEED = 0.20


class MotionTracker:
    def __init__(self):
        self.tracks = []            # dicts: c (world centroid), v (world velocity), n (updates), t
        self.dyn_pts_world = np.zeros((0, 2))
        self.dyn_vel_world = np.zeros((0, 2))

    def update(self, pose, pts_robot, t):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        if len(pts_robot) == 0:
            self.dyn_pts_world = np.zeros((0, 2)); self.dyn_vel_world = np.zeros((0, 2))
            return
        W = pts_robot @ np.array([[c, s], [-s, c]]) + np.array([x, y])
        # segments of consecutive points
        jumps = np.hypot(*np.diff(W, axis=0).T) > 0.15
        idx = np.concatenate([[0], np.nonzero(jumps)[0] + 1, [len(W)]])
        segs = []
        for a, b in zip(idx[:-1], idx[1:]):
            P = W[a:b]
            if len(P) >= 2 and np.hypot(*(P.max(0) - P.min(0))) < 0.8:
                segs.append(P)
        new = []
        for P in segs:
            cen = P.mean(0)
            best, bd = None, 0.4
            for tr in self.tracks:
                d = float(np.hypot(*(tr["c"] - cen)))
                if d < bd:
                    best, bd = tr, d
            if best is not None and t > best["t"]:
                v = (cen - best["c"]) / (t - best["t"])
                v = 0.5 * best["v"] + 0.5 * v if best["n"] > 0 else v
                new.append({"c": cen, "v": v, "n": best["n"] + 1, "t": t, "P": P})
            else:
                new.append({"c": cen, "v": np.zeros(2), "n": 0, "t": t, "P": P})
        self.tracks = new
        dp, dv = [], []
        for tr in new:
            if tr["n"] >= 2 and np.hypot(*tr["v"]) > DYN_SPEED:
                dp.append(tr["P"]); dv.append(np.repeat(tr["v"][None], len(tr["P"]), 0))
        self.dyn_pts_world = np.concatenate(dp) if dp else np.zeros((0, 2))
        self.dyn_vel_world = np.concatenate(dv) if dv else np.zeros((0, 2))

    def robot_frame(self, pose):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        P = (self.dyn_pts_world - np.array([x, y])) @ R
        V = self.dyn_vel_world @ R
        return P, V


def _min_clear_dynamic(cmd, P, V, n=8):
    vx, vy, w = cmd
    best = 9.9
    for k in range(1, n + 1):
        t = DYN_HORIZON * k / n
        yaw = w * t
        if abs(w) > 1e-6:
            px = (vx * math.sin(yaw) + vy * (math.cos(yaw) - 1)) / w
            py = (vx * (1 - math.cos(yaw)) + vy * math.sin(yaw)) / w
        else:
            px, py = vx * t, vy * t
        Q = P + V * t
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = Q[:, 0] - px, Q[:, 1] - py
        best = min(best, float(rect_dist(c * dx + s * dy, -s * dx + c * dy).min()))
    return best


class DynamicSafetyFilter(SafetyFilter):
    """v1 plus a check against the projected moving obstacles."""

    def __init__(self, enabled=True):
        super().__init__(enabled)
        self.tracker = MotionTracker()
        self.pose = None

    def __call__(self, cmd, pts_robot):
        out, interv = super().__call__(cmd, pts_robot)
        if not self.enabled or self.pose is None:
            return out, interv
        P, V = self.tracker.robot_frame(self.pose)
        if len(P) == 0:
            return out, interv
        near = np.hypot(P[:, 0], P[:, 1]) < 2.5
        P, V = P[near], V[near]
        if len(P) == 0:
            return out, interv
        stay = _min_clear_dynamic(np.zeros(3), P, V)
        def ok(c):
            m = _min_clear_dynamic(c, P, V)
            return m >= DYN_MARGIN or m >= stay - 1e-3
        if ok(out):
            return out, interv
        if not interv:
            self.interventions += 1
        cands = [out * np.array([0.5, 0.5, 1.0]), np.zeros(3),
                 np.array([0.0, 0.2, 0.0]), np.array([0.0, -0.2, 0.0]), np.array([-0.12, 0.0, 0.0])]
        stat_pts = pts_robot[np.hypot(pts_robot[:, 0], pts_robot[:, 1]) < 1.5] if pts_robot is not None and len(pts_robot) else np.zeros((0, 2))
        scored = []
        for c in cands:
            if len(stat_pts) and _min_clear_along(c, stat_pts) < MARGIN and np.any(np.abs(c) > 1e-9):
                continue                                    # the evasive move must not hit static obstacles
            m = _min_clear_dynamic(c, P, V)
            if m >= DYN_MARGIN:
                return c, True
            scored.append((m, c))
        return (max(scored, key=lambda z: z[0])[1] if scored else np.zeros(3)), True
