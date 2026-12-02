"""The same :class:`~lexomotion.env.NavEnv`, but the "simulator" is the virtual
robot in its Isaac Sim twin (PhysX physics, G4 lidar by PhysX ray casting, base
with the measured kinematics, and collisions with the real scene of the twin:
chairs and stools included, which are NOT in the 2D map). It runs in real time:
the robot stops while the LLM thinks, and the episode clock is paused during
that time (``isaac/run_isaac_eval.py`` does it); the wall-clock time is stored
separately.

The robot is reached through ``isaac/ros_bridge.py``, a small TCP bridge to
ROS 2 (one JSON line per request and reply).
"""
from __future__ import annotations

import json
import math
import socket
import time

import numpy as np

from .robot import ROBOT
from .safety import rect_dist
from .sim2d import DT


class BridgeClient:
    def __init__(self, port=8765, host="127.0.0.1"):
        self.s = socket.create_connection((host, port), timeout=30)
        self.f = self.s.makefile("rwb")

    def call(self, **req):
        self.f.write((json.dumps(req) + "\n").encode()); self.f.flush()
        return json.loads(self.f.readline())


class IsaacSim:
    """The interface of :class:`lexomotion.sim2d.Sim`, on top of the Isaac Sim robot."""

    def __init__(self, spec, client: BridgeClient):
        self.spec, self.g, self.c = spec, spec.grid, client
        rep = self.c.call(op="place", pose=list(spec.start))
        self.placed = bool(rep.get("ok"))
        self.t0 = time.monotonic()
        self.t = 0.0
        self.collided, self.collision_kind = False, ""
        self.path_len = 0.0
        self.v = np.zeros(3)
        self.peds = []
        self._scan, self._last_scan_t, self._scan_stamp = None, -1.0, None
        self.angles = None
        self.drive_time = 0.0
        self._refresh()

    def _refresh(self):
        for _ in range(50):
            r = self.c.call(op="state")
            if r.get("ok"):
                break
            time.sleep(0.1)
        x, y, yaw = r["pose"]
        if hasattr(self, "x"):
            self.path_len += math.hypot(x - self.x, y - self.y)
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.t = time.monotonic() - self.t0
        if r["scan_t"] != self._scan_stamp:
            rng = np.array(r["ranges"], float)
            rng[(rng <= 0) | ~np.isfinite(rng) | (rng < ROBOT.r_min) | (rng > ROBOT.r_max)] = np.inf
            n = len(rng)
            ang = r["angle_min"] + r["angle_inc"] * np.arange(n)
            ang = (ang + math.pi) % (2 * math.pi) - math.pi
            rng[np.abs(ang) > ROBOT.blocked_angle] = np.inf
            self.angles, self._scan = ang, rng
            self._scan_stamp = r["scan_t"]
            self._last_scan_t = self.t

    @property
    def pose(self):
        return np.array([self.x, self.y, self.yaw])

    def scan(self, force=False):
        return self._scan

    def scan_points_robot(self):
        r = self._scan
        ok = np.isfinite(r)
        a = self.angles[ok]
        return np.stack([ROBOT.lidar_x + r[ok] * np.cos(a), r[ok] * np.sin(a)], 1)

    def goal_polar(self):
        gx, gy = self.spec.goal
        dx, dy = gx - self.x, gy - self.y
        return math.hypot(dx, dy), (math.atan2(dy, dx) - self.yaw + math.pi) % (2 * math.pi) - math.pi

    def geo_dist(self):
        from .sim2d import Sim
        return Sim.geo_dist(self)

    def min_clearance(self):
        p = self.scan_points_robot()
        return float(rect_dist(p[:, 0], p[:, 1]).min()) if len(p) else 9.9

    def step(self, cmd):
        """Send the command and wait for the next 50 ms tick."""
        t_start = time.monotonic()
        self.c.call(op="cmd", v=[float(v) for v in cmd])
        self.v = np.asarray(cmd, float)
        if np.any(np.abs(self.v) > 1e-6):
            self.drive_time += DT
        rem = DT - (time.monotonic() - t_start)
        if rem > 0:
            time.sleep(rem)
        self._refresh()
        # contact: the edge of the footprint touches something (the Isaac base
        # slides along whatever it hits; counted as a collision, as in 2D)
        if self.min_clearance() < 0.01:
            self.collided, self.collision_kind = True, "contact"
        return self.collided

    def stop(self):
        self.c.call(op="cmd", v=[0.0, 0.0, 0.0])
