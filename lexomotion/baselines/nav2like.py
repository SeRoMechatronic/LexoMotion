"""Baseline B1 (classical) in the 2D benchmark: the equivalent of the robot's
Nav2 configuration (``configs/robot/jetauto_pro.yaml``):

* NavFn-like global planner (Dijkstra/A* on the costmap; here, the on-board
  memory: no prior map, unknown space free as with ``allow_unknown``), at 1 Hz;
* DWB/DWA local controller at 10 Hz with the robot limits: vx in
  [0, 0.26] m/s, vy = 0 (the robot's Nav2 does not use lateral motion), w in
  [-1, 1] rad/s, accelerations of 2.5 m/s^2 and 3.2 rad/s^2; critics: alignment
  with the route and with the goal, distance to obstacles (footprint) and speed;
* recovery tree: without 0.1 m of progress in 10 s, spin and back up 0.15 m,
  as in the default Nav2 behaviour tree.
"""
from __future__ import annotations

import math

import numpy as np

from ..mapping import lookahead
from ..safety import rect_dist

VX = np.linspace(0.0, 0.26, 7)
WZ = np.linspace(-1.0, 1.0, 15)
SIM_T = 1.5
CTRL_K = 2            # 10 Hz


class Nav2Like:
    name = "Nav2-like (A*+DWA)"

    def __init__(self):
        self.t_last_plan = -9.0
        self.prog_t, self.prog_d = 0.0, None
        self.recovery = []

    def _score(self, env, pts, path):
        x, y, yaw = env.sim.pose
        v0 = env.sim.v
        best, best_cmd = -1e9, np.zeros(3)
        tgt = lookahead(path, (x, y), 0.8) if path is not None else np.asarray(env.spec.goal)
        if tgt is None:
            tgt = np.asarray(env.spec.goal)
        for vx in VX:
            if abs(vx - v0[0]) > 2.5 * 0.2 + 1e-6:
                continue
            for w in WZ:
                if abs(w - v0[2]) > 3.2 * 0.4 + 1e-6:
                    continue
                # trajectory at constant (vx, w)
                ts = np.linspace(0.15, SIM_T, 8)
                th = w * ts
                if abs(w) > 1e-6:
                    px, py = vx * np.sin(th) / w, vx * (1 - np.cos(th)) / w
                else:
                    px, py = vx * ts, 0 * ts
                clr = 9.9
                if len(pts):
                    for k in (2, 4, 7):
                        c, s = math.cos(th[k]), math.sin(th[k])
                        dx, dy = pts[:, 0] - px[k], pts[:, 1] - py[k]
                        clr = min(clr, float(rect_dist(c * dx + s * dy, -s * dx + c * dy).min()))
                if clr < 0.03:
                    continue
                # end point in the world frame
                ex = x + math.cos(yaw) * px[-1] - math.sin(yaw) * py[-1]
                ey = y + math.sin(yaw) * px[-1] + math.cos(yaw) * py[-1]
                eyaw = yaw + th[-1]
                d_tgt = math.hypot(tgt[0] - ex, tgt[1] - ey)
                head = abs((math.atan2(tgt[1] - ey, tgt[0] - ex) - eyaw + math.pi) % (2 * math.pi) - math.pi)
                score = (-3.0 * d_tgt - 0.8 * head + 1.0 * min(clr, 0.5) + 0.5 * vx)
                if score > best:
                    best, best_cmd = score, np.array([vx, 0.0, w])
        return best_cmd

    def act(self, env):
        """One 10 Hz command. Returns (cmd, number of 20 Hz cycles)."""
        if self.recovery:
            return self.recovery.pop(0), CTRL_K
        t = env.sim.t
        if t - self.t_last_plan >= 1.0:
            env.replan(); self.t_last_plan = t
        d = env.sim.goal_polar()[0]
        if self.prog_d is None or self.prog_d - d > 0.1:
            self.prog_d, self.prog_t = d, t
        elif t - self.prog_t > 10.0:
            # recovery: spin about 1.57 rad and back up 0.15 m
            self.recovery = [np.array([0, 0, 1.0])] * 8 + [np.array([-0.1, 0, 0])] * 8
            self.prog_d, self.prog_t = d, t
            env.mem.hits[env.mem.hits < 6] = 0     # clear the costmap (ClearCostmap)
            return self.recovery.pop(0), CTRL_K
        pts = env.obstacle_points()
        if len(pts):
            pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < 2.0]
        rho, th = env.sim.goal_polar()
        if rho < 0.4:      # final approach (like the GoalChecker + rotation)
            return np.array([min(0.15, rho), 0.0, float(np.clip(1.5 * th, -1, 1))]), CTRL_K
        return self._score(env, pts, env.path), CTRL_K


def run_episode(env, policy=None, log_every=None):
    policy = policy or Nav2Like()
    while not env.done:
        cmd, k = policy.act(env)
        env.micro_step(cmd, k)
    return env.metrics()
