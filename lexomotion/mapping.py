"""On-board spatial memory (no prior map): an occupancy grid built from the G4
scans and the robot pose, and an A*/Dijkstra planner on top of it (unknown
space counts as free, like Nav2 with ``allow_unknown``). It is used by the
Nav2-like baseline, by the FOLLOW-ROUTE primitive and by the route hint of the
prompt.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric

from .robot import ROBOT


@nb.njit(cache=True)
def _integrate(hits, frees, res, x0, y0, ox, oy, angles, ranges, rmax_free):
    H, W = hits.shape
    for k in range(angles.shape[0]):
        r = ranges[k]
        hit = np.isfinite(r)
        L = r if hit else rmax_free
        if L > rmax_free:
            L = rmax_free; hit = False
        dx = math.cos(angles[k]); dy = math.sin(angles[k])
        n = int(L / (res * 0.5))
        for s in range(n):
            t = s * res * 0.5
            j = int(math.floor((ox + dx * t - x0) / res)); i = int(math.floor((oy + dy * t - y0) / res))
            if i < 0 or j < 0 or i >= H or j >= W:
                break
            if frees[i, j] < 100:
                frees[i, j] += 1
        if hit:
            j = int(math.floor((ox + dx * r - x0) / res)); i = int(math.floor((oy + dy * r - y0) / res))
            if 0 <= i < H and 0 <= j < W and hits[i, j] < 100:
                hits[i, j] += 3


class MemoryMap:
    def __init__(self, shape, res, x0, y0):
        self.hits = np.zeros(shape, np.int16)
        self.frees = np.zeros(shape, np.int16)
        self.res, self.x0, self.y0 = res, x0, y0
        self.visits = np.zeros((shape[0] // 10 + 1, shape[1] // 10 + 1), np.int32)   # 0.5 m cells
        self._plan_cache = None

    def integrate(self, pose, scan, angles):
        x, y, yaw = pose
        ox, oy = x + ROBOT.lidar_x * math.cos(yaw), y + ROBOT.lidar_x * math.sin(yaw)
        ok = np.isfinite(scan) | (np.abs(angles) <= ROBOT.blocked_angle)
        _integrate(self.hits, self.frees, self.res, self.x0, self.y0, ox, oy,
                   (angles + yaw)[ok], scan[ok], 6.0)
        i, j = int((y - self.y0) / self.res) // 10, int((x - self.x0) / self.res) // 10
        if 0 <= i < self.visits.shape[0] and 0 <= j < self.visits.shape[1]:
            self.visits[i, j] += 1

    def occupied(self):
        return (self.hits >= 3) & (self.hits >= self.frees)

    def known(self):
        return (self.hits + self.frees) > 0

    def visits_at(self, x, y):
        i, j = int((y - self.y0) / self.res) // 10, int((x - self.x0) / self.res) // 10
        if 0 <= i < self.visits.shape[0] and 0 <= j < self.visits.shape[1]:
            return int(self.visits[i, j])
        return 0

    # --------------------------------------------------------------- planning
    def plan(self, start_xy, goal_xy, unknown_cost=1.0):
        """Route (array of points) from the start to the goal; None if there is none.
        Costs follow a Nav2 costmap with the robot footprint:
          d < 0.14 m (half width 0.13 + 1 cm)            -> lethal (the centre does not fit);
          0.14-0.23 m (up to the circumscribed radius + 6 cm) -> very expensive (x30);
          0.23-0.45 m                                     -> expensive, decaying linearly (inflation);
        and the surroundings of the start are never lethal (when the robot already
        touches something), so that it can always leave the place where it is."""
        occ = self.occupied()
        d = ndimage.distance_transform_edt(~occ) * self.res
        cost = np.ones(occ.shape)
        cost += 3.0 * np.clip((0.45 - d) / 0.22, 0, 1)
        cost[d < 0.23] = 30.0
        cost[~self.known()] *= unknown_cost
        lethal = d < 0.14
        H, W = occ.shape
        si, sj = int((start_xy[1] - self.y0) / self.res), int((start_xy[0] - self.x0) / self.res)
        gi, gj = int((goal_xy[1] - self.y0) / self.res), int((goal_xy[0] - self.x0) / self.res)
        if not (0 <= gi < H and 0 <= gj < W and 0 <= si < H and 0 <= sj < W):
            return None
        r = 5                                          # 0.25 m around the start
        lethal[max(si - r, 0):si + r + 1, max(sj - r, 0):sj + r + 1] = False
        lethal[gi, gj] = False
        cost[lethal] = np.inf
        m = MCP_Geometric(cost, fully_connected=True)
        dist, _ = m.find_costs([(si, sj)], [(gi, gj)])
        if not np.isfinite(dist[gi, gj]):
            return None
        tb = m.traceback((gi, gj))
        pts = np.array([(self.x0 + (j + 0.5) * self.res, self.y0 + (i + 0.5) * self.res) for i, j in tb])
        return pts


def path_length(p):
    if p is None or len(p) < 2:
        return 0.0
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T)))


def lookahead(path, xy, L=0.6):
    """Point of the route at a distance L (along the route) from the closest point."""
    if path is None or len(path) == 0:
        return None
    d = np.hypot(path[:, 0] - xy[0], path[:, 1] - xy[1])
    k = int(np.argmin(d))
    acc = 0.0
    for m in range(k, len(path) - 1):
        acc += math.hypot(*(path[m + 1] - path[m]))
        if acc >= L:
            return path[m + 1]
    return path[-1]
