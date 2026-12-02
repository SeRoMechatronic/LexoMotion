"""Fast 2D simulator of the JetAuto Pro, calibrated against the physical robot
and its Isaac Sim twin.

It is used (i) for training (classifier, STaR, GRPO, PPO), because it can clone
its state and try alternatives from the same instant, and (ii) for the large
benchmark (>= 100 episodes per scenario and method). Isaac Sim validates the
results afterwards (``isaac/``).

Model:
  * mecanum base as in the Isaac Sim twin: the velocity follows the command
    with bounded acceleration (2 m/s^2, 20 rad/s^2), only a fraction of the
    command is executed (99 % of the rotation) and the command has a latency;
  * 0.30 x 0.26 m footprint; a collision is the footprint touching an
    occupied cell or a pedestrian;
  * G4 lidar: 756 rays, 11.8 Hz, 0.12-16 m, 4.8 mm of noise, blocked |a| > 1.65 rad;
  * pedestrians: discs of r = 0.25 m walking between free points at 0.3-0.8 m/s;
  * domain randomisation of the actuation gains, latency and lidar dropout.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numba as nb
import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric

from .maps import Grid
from .robot import ROBOT

DT = 0.05            # s, control cycle (20 Hz)
SUB = 5              # physics sub-steps per cycle (100 Hz)
PED_R = 0.25


# ------------------------------------------------------------------ ray casting
@nb.njit(cache=True, fastmath=True)
def _raycast(occ, res, x0, y0, ox, oy, angles, rmax, peds, ped_r):
    H, W = occ.shape
    n = angles.shape[0]
    out = np.full(n, np.inf)
    for k in range(n):
        dx = math.cos(angles[k]); dy = math.sin(angles[k])
        # DDA (Amanatides-Woo)
        gx = (ox - x0) / res; gy = (oy - y0) / res
        j = int(math.floor(gx)); i = int(math.floor(gy))
        stepj = 1 if dx > 0 else -1
        stepi = 1 if dy > 0 else -1
        tdx = abs(1.0 / dx) if abs(dx) > 1e-12 else 1e30
        tdy = abs(1.0 / dy) if abs(dy) > 1e-12 else 1e30
        tmx = ((j + 1 - gx) if dx > 0 else (gx - j)) * tdx
        tmy = ((i + 1 - gy) if dy > 0 else (gy - i)) * tdy
        t = 0.0
        tmax = rmax / res
        hit = np.inf
        while t < tmax:
            if i < 0 or j < 0 or i >= H or j >= W:
                break
            if occ[i, j] != 0:
                hit = t * res
                break
            if tmx < tmy:
                t = tmx; tmx += tdx; j += stepj
            else:
                t = tmy; tmy += tdy; i += stepi
        # pedestrians (discs)
        for p in range(peds.shape[0]):
            cx = peds[p, 0] - ox; cy = peds[p, 1] - oy
            b = cx * dx + cy * dy
            c = cx * cx + cy * cy - ped_r * ped_r
            disc = b * b - c
            if disc >= 0.0:
                tt = b - math.sqrt(disc)
                if tt > 0.0 and tt < hit:
                    hit = tt
        out[k] = hit
    return out


@nb.njit(cache=True)
def _footprint_hits(occ, res, x0, y0, pts):
    H, W = occ.shape
    for k in range(pts.shape[0]):
        j = int(math.floor((pts[k, 0] - x0) / res))
        i = int(math.floor((pts[k, 1] - y0) / res))
        if i < 0 or j < 0 or i >= H or j >= W:
            return True
        if occ[i, j] != 0:
            return True
    return False


def _footprint_local(step=0.025):
    L, Wd = ROBOT.length / 2, ROBOT.width / 2
    xs = np.arange(-L, L + 1e-9, step); ys = np.arange(-Wd, Wd + 1e-9, step)
    pts = [(x, -Wd) for x in xs] + [(x, Wd) for x in xs] + [(-L, y) for y in ys] + [(L, y) for y in ys]
    return np.array(pts, float)


FOOT = _footprint_local()


def footprint_world(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return FOOT @ R.T + np.array([x, y])


def rect_circle_dist(x, y, yaw, px, py):
    """Distance from the edge of the footprint to a point (negative inside)."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - x, py - y
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    qx, qy = abs(lx) - ROBOT.length / 2, abs(ly) - ROBOT.width / 2
    out = math.hypot(max(qx, 0), max(qy, 0))
    return out + min(max(qx, qy), 0.0)


# ------------------------------------------------------------------ geodesic distance
def inflate(occ, r):
    d = ndimage.distance_transform_edt(occ == 0) * 0.05
    return (d < r).astype(np.uint8)


def geodesic_from(grid: Grid, goal_xy, inflate_r=ROBOT.radius):
    """Geodesic distance (m) from every cell to the goal on the inflated map."""
    inf = inflate(grid.occ, inflate_r)
    cost = np.where(inf > 0, np.inf, 1.0)
    gi, gj = grid.w2c(*goal_xy)
    m = MCP_Geometric(cost, fully_connected=True)
    dist, _ = m.find_costs([(int(gi), int(gj))])
    return dist * grid.res


# ------------------------------------------------------------------ pedestrians
@dataclass
class Pedestrian:
    path: np.ndarray            # (N, 2) waypoints (walked back and forth)
    speed: float
    k: int = 0
    pos: np.ndarray = None
    dirn: int = 1
    polite: bool = True


@dataclass
class DomainRand:
    lin_gain: float = 1.0       # executed fraction of the commanded forward motion
    lat_gain: float = 1.0
    turn_gain: float = 0.99
    latency_steps: int = 2      # 10 ms sub-steps
    dropout: float = 0.0
    noise: float = ROBOT.range_noise

    @staticmethod
    def sample(rng, on=True):
        if not on:
            return DomainRand()
        # actuation gains measured on the physical robot (98.5 % forward, 100 %
        # lateral, 97.8-102.2 % rotation), widened slightly
        return DomainRand(lin_gain=float(rng.uniform(0.93, 1.0)),
                          lat_gain=float(rng.uniform(0.85, 1.0)),
                          turn_gain=float(rng.uniform(0.95, 1.03)),
                          latency_steps=int(rng.integers(1, 7)),     # 10-60 ms
                          dropout=0.02, noise=ROBOT.range_noise)


@dataclass
class EpisodeSpec:
    grid: Grid
    start: tuple
    goal: tuple
    geo: float                  # geodesic length l* (m)
    peds: list = field(default_factory=list)
    dr: DomainRand = field(default_factory=DomainRand)
    t_max: float = 120.0
    seed: int = 0
    scenario: str = ""
    geo_field: np.ndarray = None   # geodesic distance to the goal (privileged: rewards and metrics only)


class Sim:
    def __init__(self, spec: EpisodeSpec, seed: int = 0):
        self.spec = spec
        self.g = spec.grid
        self.rng = np.random.default_rng(seed)
        x, y, yaw = spec.start
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.v = np.zeros(3)                       # vx, vy, w in the body frame
        self.cmd_queue = [np.zeros(3)] * max(spec.dr.latency_steps, 1)
        self.t = 0.0
        self.collided = False
        self.collision_kind = ""
        self.path_len = 0.0
        self.peds = copy.deepcopy(spec.peds)
        for p in self.peds:
            if p.pos is None:
                p.pos = p.path[0].copy()
        self.angles = np.linspace(-math.pi, math.pi, ROBOT.n_rays, endpoint=False)
        self.blocked = np.abs(self.angles) > ROBOT.blocked_angle
        self._last_scan_t = -1.0
        self._scan = None
        self.min_clear_hist = []

    # -------------------------------------------------------------- utilities
    def clone(self):
        return copy.deepcopy(self)

    @property
    def pose(self):
        return np.array([self.x, self.y, self.yaw])

    def goal_polar(self):
        gx, gy = self.spec.goal
        dx, dy = gx - self.x, gy - self.y
        rho = math.hypot(dx, dy)
        th = (math.atan2(dy, dx) - self.yaw + math.pi) % (2 * math.pi) - math.pi
        return rho, th

    def geo_dist(self):
        """Geodesic (privileged) distance to the goal from the current pose."""
        f = self.spec.geo_field
        i, j = self.g.w2c(self.x, self.y)
        H, W = f.shape
        if 0 <= i < H and 0 <= j < W and np.isfinite(f[i, j]):
            return float(f[i, j])
        # touching a wall (inside the inflation): best neighbouring cell + the jump
        i0, i1, j0, j1 = max(i - 6, 0), min(i + 7, H), max(j - 6, 0), min(j + 7, W)
        sub = f[i0:i1, j0:j1]
        if np.isfinite(sub).any():
            ii, jj = np.unravel_index(np.nanargmin(np.where(np.isfinite(sub), sub, np.nan)), sub.shape)
            cx, cy = self.g.c2w(i0 + ii, j0 + jj)
            return float(sub[ii, jj]) + math.hypot(cx - self.x, cy - self.y)
        return math.hypot(self.spec.goal[0] - self.x, self.spec.goal[1] - self.y) * 1.5

    def ped_array(self):
        if not self.peds:
            return np.zeros((0, 2))
        return np.array([p.pos for p in self.peds])

    # -------------------------------------------------------------- sensors
    def scan(self, force=False):
        """G4 scan in the robot frame (angles ``self.angles``, lidar centre 0.096 m
        ahead of the base centre). Inf = no return or blocked. Runs at 11.8 Hz."""
        if force or self._scan is None or self.t - self._last_scan_t >= 1.0 / ROBOT.lidar_hz - 1e-9:
            ox = self.x + ROBOT.lidar_x * math.cos(self.yaw)
            oy = self.y + ROBOT.lidar_x * math.sin(self.yaw)
            r = _raycast(self.g.occ, self.g.res, self.g.x0, self.g.y0, ox, oy,
                         self.angles + self.yaw, ROBOT.r_max, self.ped_array(), PED_R)
            dr = self.spec.dr
            if dr.noise > 0:
                r = r + self.rng.normal(0, dr.noise, r.shape)
            r[r < ROBOT.r_min] = np.inf
            r[self.blocked] = np.inf
            if dr.dropout > 0:
                r[self.rng.random(r.shape) < dr.dropout] = np.inf
            self._scan = r
            self._last_scan_t = self.t
        return self._scan

    def scan_points_robot(self):
        r = self.scan()
        ok = np.isfinite(r)
        a = self.angles[ok]
        return np.stack([ROBOT.lidar_x + r[ok] * np.cos(a), r[ok] * np.sin(a)], 1)

    def min_clearance(self):
        """Distance from the edge of the footprint to the nearest obstacle or
        pedestrian (simulator ground truth, for metrics and rewards)."""
        # static obstacles: distance transform sampled along the footprint
        best = 9.9
        if not hasattr(self, "_dt"):
            self._dt = ndimage.distance_transform_edt(self.g.occ == 0) * self.g.res
        pts = footprint_world(self.x, self.y, self.yaw)
        ii, jj = self.g.w2c(pts[:, 0], pts[:, 1])
        H, W = self.g.occ.shape
        ok = (ii >= 0) & (jj >= 0) & (ii < H) & (jj < W)
        if ok.any():
            best = float(self._dt[ii[ok], jj[ok]].min())
        for p in self.peds:
            best = min(best, rect_circle_dist(self.x, self.y, self.yaw, p.pos[0], p.pos[1]) - PED_R)
        return best

    # -------------------------------------------------------------- dynamics
    def _peds_step(self, dt):
        for p in self.peds:
            tgt = p.path[p.k]
            d = tgt - p.pos
            dist = float(np.hypot(*d))
            speed = p.speed
            # Nobody walks into the robot. Polite pedestrians give way early (at
            # 0.7 m from the robot centre when it is ahead of them); the others
            # keep walking without giving way, but stop before touching the
            # footprint (clearance < 0.10 m along their direction of travel).
            # A collision with a pedestrian therefore only happens when the
            # ROBOT drives into them.
            rel = np.array([self.x, self.y]) - p.pos
            ahead = dist > 1e-6 and np.dot(rel, d) > 0
            gap = rect_circle_dist(self.x, self.y, self.yaw, p.pos[0], p.pos[1]) - PED_R
            if ahead and ((p.polite and np.hypot(*rel) < 0.7) or gap < 0.10):
                speed = 0.0
            if dist < 0.05:
                p.k += p.dirn
                if p.k >= len(p.path) or p.k < 0:
                    p.dirn *= -1
                    p.k = int(np.clip(p.k + 2 * p.dirn, 0, len(p.path) - 1))
                continue
            p.pos = p.pos + d / dist * min(speed * dt, dist)

    def step(self, cmd):
        """One control cycle (DT) with the body-frame command cmd = (vx, vy, w)."""
        cmd = np.array([np.clip(cmd[0], -ROBOT.v_max, ROBOT.v_max),
                        np.clip(cmd[1], -ROBOT.vy_max, ROBOT.vy_max),
                        np.clip(cmd[2], -ROBOT.w_max, ROBOT.w_max)], float)
        dr = self.spec.dr
        gains = np.array([dr.lin_gain, dr.lat_gain, dr.turn_gain])
        h = DT / SUB
        for _ in range(SUB):
            self.cmd_queue.append(cmd)
            applied = self.cmd_queue.pop(0) * gains
            al, aa = ROBOT.acc_lin * h, ROBOT.acc_ang * h
            dv = np.clip(applied - self.v, [-al, -al, -aa], [al, al, aa])
            v = self.v + dv
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            nx = self.x + (c * v[0] - s * v[1]) * h
            ny = self.y + (s * v[0] + c * v[1]) * h
            nyaw = (self.yaw + v[2] * h + math.pi) % (2 * math.pi) - math.pi
            self._peds_step(h)
            pts = footprint_world(nx, ny, nyaw)
            hit_static = _footprint_hits(self.g.occ, self.g.res, self.g.x0, self.g.y0, pts)
            hit_ped = any(rect_circle_dist(nx, ny, nyaw, p.pos[0], p.pos[1]) < PED_R for p in self.peds)
            if hit_static or hit_ped:
                self.collided = True
                self.collision_kind = "static" if hit_static else "pedestrian"
                self.v_at_collision = v.copy()
                self.v = np.zeros(3)
                break
            self.path_len += math.hypot(nx - self.x, ny - self.y)
            self.x, self.y, self.yaw, self.v = nx, ny, nyaw, v
            self.t += h
        return self.collided


# ------------------------------------------------------------------ episodes
def _free_cells(grid: Grid, clear_min):
    cl = grid.clearance()
    return np.argwhere(cl >= clear_min), cl


def make_episode(grid: Grid, seed: int, scenario: str, dmin=5.0, dmax=14.0,
                 n_peds=(0, 0), boxes=(0, 0), domain_rand=True, t_factor=3.0):
    """Sample a start and a goal with l* in [dmin, dmax] (geodesic length on the
    inflated map), loose boxes and pedestrians; deterministic for a seed."""
    rng = np.random.default_rng(seed)
    g = grid.copy()
    # random boxes (warehouse)
    nb_ = int(rng.integers(boxes[0], boxes[1] + 1)) if boxes[1] > 0 else 0
    free, cl = _free_cells(g, 0.6)
    for _ in range(nb_):
        i, j = free[rng.integers(len(free))]
        x, y = g.c2w(i, j)
        s = float(rng.uniform(0.4, 0.8))
        ii, jj = g.w2c(np.array([x - s / 2, x + s / 2]), np.array([y - s / 2, y + s / 2]))
        g.occ[max(ii[0], 0):ii[1] + 1, max(jj[0], 0):jj[1] + 1] = 1
    free, cl = _free_cells(g, 0.40)
    for _try in range(400):
        if scenario == "culdesac" and "traps" in g.meta:
            # goal behind (above) a U, start below it: the U lies in between
            xc, yc, uw, ud = g.meta["traps"][int(rng.integers(len(g.meta["traps"])))]
            gx = xc + float(rng.uniform(-0.3, 0.3)) * uw
            gy = yc + ud / 2 + float(rng.uniform(0.7, 2.0))
            sx = xc + float(rng.uniform(-0.25, 0.25)) * uw
            sy = yc - ud / 2 - float(rng.uniform(1.2, 2.5))
            ci, cj = g.w2c(np.array([sx, gx]), np.array([sy, gy]))
            H, W = g.occ.shape
            if not (0 <= ci.min() and ci.max() < H and 0 <= cj.min() and cj.max() < W):
                continue
            if cl[ci[0], cj[0]] < 0.40 or cl[ci[1], cj[1]] < 0.40:
                continue
            s_xy, g_xy = (float(sx), float(sy)), (float(gx), float(gy))
        else:
            a, b = free[rng.integers(len(free))], free[rng.integers(len(free))]
            s_xy = tuple(float(v) for v in g.c2w(*a)); g_xy = tuple(float(v) for v in g.c2w(*b))
            if math.hypot(s_xy[0] - g_xy[0], s_xy[1] - g_xy[1]) < dmin * 0.6:
                continue
        geo = geodesic_from(g, g_xy)
        si, sj = g.w2c(*s_xy)
        L = float(geo[si, sj])
        if not np.isfinite(L) or not (dmin <= L <= dmax):
            continue
        yaw = float(rng.uniform(-math.pi, math.pi))
        if scenario == "culdesac":
            yaw = math.pi / 2 + float(rng.uniform(-0.4, 0.4))     # facing the U
        # pedestrians
        peds = []
        npd = int(rng.integers(n_peds[0], n_peds[1] + 1)) if n_peds[1] > 0 else 0
        for _ in range(npd):
            for _t in range(50):
                a2, b2 = free[rng.integers(len(free))], free[rng.integers(len(free))]
                pa = np.array(g.c2w(*a2)); pb = np.array(g.c2w(*b2))
                if np.hypot(*(pa - np.array(s_xy))) < 1.5 or np.hypot(*(pb - np.array(s_xy))) < 1.5:
                    continue
                if np.hypot(*(pa - pb)) < 3.0:
                    continue
                path = _ped_path(g, pa, pb)
                if path is None:
                    continue
                peds.append(Pedestrian(path=path, speed=float(rng.uniform(0.3, 0.8)),
                                       polite=bool(rng.random() < 0.5)))
                break
        spec = EpisodeSpec(grid=g, start=(s_xy[0], s_xy[1], yaw), goal=g_xy, geo=L, peds=peds, geo_field=geo.astype(np.float32),
                           dr=DomainRand.sample(rng, domain_rand),
                           t_max=max(60.0, t_factor * L / 0.20), seed=seed, scenario=scenario)
        return spec
    raise RuntimeError(f"no valid start/goal found in {grid.name}")


def _ped_path(g: Grid, a, b):
    inf = inflate(g.occ, PED_R + 0.05)
    cost = np.where(inf > 0, np.inf, 1.0)
    ai, aj = g.w2c(*a); bi, bj = g.w2c(*b)
    if not np.isfinite(cost[ai, aj]) or not np.isfinite(cost[bi, bj]):
        return None
    m = MCP_Geometric(cost, fully_connected=True)
    d, _ = m.find_costs([(int(ai), int(aj))], [(int(bi), int(bj))])
    if not np.isfinite(d[bi, bj]):
        return None
    tb = m.traceback((int(bi), int(bj)))
    pts = np.array([g.c2w(i, j) for i, j in tb[::6]] + [g.c2w(bi, bj)], float)
    return pts


SCENARIO_CFG = {
    # scenario: pedestrians, boxes, minimum and maximum geodesic length
    "office": dict(n_peds=(0, 0), boxes=(0, 0), dmin=5.0, dmax=16.0),
    "culdesac": dict(n_peds=(0, 0), boxes=(0, 0), dmin=4.0, dmax=16.0),
    "warehouse": dict(n_peds=(3, 6), boxes=(4, 10), dmin=6.0, dmax=18.0),
    "twin": dict(n_peds=(0, 2), boxes=(0, 0), dmin=4.0, dmax=14.0),
}
