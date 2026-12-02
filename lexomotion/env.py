"""Navigation environment: simulator + on-board memory + safety filter + reward.
It is shared by ALL methods, which receive the same information: the goal
relative to the robot, the G4 scan and the robot pose. No method receives a
prior map of the room.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import actions as A
from .mapping import MemoryMap, path_length
from .robot import ROBOT
from .safety import SafetyFilter
from .sim2d import DT, Sim
from .state import Obs, safety_flags, sectors_from_scan

GOAL_TOL = 0.15                       # m


class RewardCfg:
    lam_prog = 10.0                   # per metre of GEODESIC progress (Euclidean progress rewards driving into a U trap)
    lam_col = 10.0
    lam_prox = 10.0
    d_safe = 0.25                     # m from the edge of the footprint
    lam_smooth = 0.5
    lam_time = 0.2                    # per second
    r_success = 100.0
    r_collision = -50.0
    r_timeout = -25.0


class NavEnv:
    def __init__(self, spec, seed=0, safety=True, reward=RewardCfg, sim=None):
        self.spec = spec
        self.sim = sim if sim is not None else Sim(spec, seed)
        g = spec.grid
        self.mem = MemoryMap(g.occ.shape, g.res, g.x0, g.y0)
        if safety == "dynamic":                  # v2 filter (with the velocity of moving obstacles)
            from .safety import DynamicSafetyFilter
            self.safety = DynamicSafetyFilter(enabled=True)
        else:
            self.safety = SafetyFilter(enabled=bool(safety))
        self.R = reward
        self.v_prev = np.zeros(3)
        self.a_prev = np.zeros(3)
        self.done = False
        self.outcome = ""
        self.path = None
        self.history = []                      # (x, y) per decision
        self.last_actions = []
        self.n_decisions = 0
        self.min_clear = 9.9
        self.violations = 0                    # ENTRIES into the safety zone (clearance < 0.05 m)
        self._in_zone = False
        self.cycles = 0
        self.ret = 0.0
        self.traj = [(self.sim.x, self.sim.y, self.sim.yaw)]
        self._integrate()
        self.replan()

    # ------------------------------------------------------------ utilities
    def clone(self):
        """Independent copy for counterfactuals and GRPO (the spec is shared)."""
        spec = self.spec
        self.spec = None; self.sim.spec = None
        c = copy.deepcopy(self)
        self.spec = spec; self.sim.spec = spec
        c.spec = spec; c.sim.spec = spec
        c.sim.g = spec.grid
        return c

    def _integrate(self):
        scan = self.sim.scan()
        if self.sim._last_scan_t == self.sim.t:
            self.mem.integrate(self.sim.pose, scan, self.sim.angles)
            tr = getattr(self.safety, "tracker", None)
            if tr is not None:
                tr.update(self.sim.pose, self.sim.scan_points_robot(), self.sim.t)
        if hasattr(self.safety, "pose"):
            self.safety.pose = self.sim.pose

    def obstacle_points(self):
        """Obstacle points in the robot frame: G4 + memory (for the rear)."""
        pts = self.sim.scan_points_robot()
        occ = self.mem.occupied()
        x, y, yaw = self.sim.pose
        i, j = int((y - self.mem.y0) / self.mem.res), int((x - self.mem.x0) / self.mem.res)
        r = 24
        sub = occ[max(i - r, 0):i + r, max(j - r, 0):j + r]
        ii, jj = np.nonzero(sub)
        if len(ii):
            wx = self.mem.x0 + (jj + max(j - r, 0) + 0.5) * self.mem.res
            wy = self.mem.y0 + (ii + max(i - r, 0) + 0.5) * self.mem.res
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = wx - x, wy - y
            mp = np.stack([c * dx + s * dy, -s * dx + c * dy], 1)
            mp = mp[mp[:, 0] < -0.05]                 # only behind the robot (where the G4 is blind)
            pts = np.concatenate([pts, mp]) if len(pts) else mp
        return pts

    def replan(self):
        self.path = self.mem.plan((self.sim.x, self.sim.y), self.spec.goal)
        return self.path

    # ------------------------------------------------------------ observation
    def observe(self) -> Obs:
        rho, th = self.sim.goal_polar()
        scan = self.sim.scan()
        sec, vis = sectors_from_scan(scan, self.sim.angles)
        pts = self.obstacle_points()
        flags = safety_flags(pts)
        prog = 0.0
        if len(self.history) >= 5:
            gx, gy = self.spec.goal
            x5, y5 = self.history[-5]
            prog = math.hypot(gx - x5, gy - y5) - rho
        hb, hl, blocked = float("nan"), float("nan"), False
        if self.path is not None and len(self.path) > 1:
            from .mapping import lookahead
            tgt = lookahead(self.path, (self.sim.x, self.sim.y), 0.8)
            hb = (math.atan2(tgt[1] - self.sim.y, tgt[0] - self.sim.x) - self.sim.yaw + math.pi) % (2 * math.pi) - math.pi
            hl = path_length(self.path)
            blocked = hl > 1.25 * rho + 0.3
        return Obs(rho=rho, theta=th, v_prev=self.v_prev.copy(), sectors=sec, visible=vis, flags=flags,
                   progress=prog, revisits=self.mem.visits_at(self.sim.x, self.sim.y) // 10,
                   hint_bearing=hb, hint_len=hl, straight_blocked=blocked,
                   last_actions=list(self.last_actions), t=self.sim.t)

    # ------------------------------------------------------------ execution
    def _cycle(self, cmd):
        """One 20 Hz cycle behind the safety filter. Returns the applied command."""
        safe, _ = self.safety(cmd, self.obstacle_points())
        self.sim.step(safe)
        self.cycles += 1
        self._integrate()
        c = self.sim.min_clearance()
        self.min_clear = min(self.min_clear, c)
        if c < 0.05 and not getattr(self, "_in_zone", False):
            self.violations += 1
        self._in_zone = c < 0.05
        self.traj.append((self.sim.x, self.sim.y, self.sim.yaw))
        return safe, c

    def _check_end(self):
        rho, _ = self.sim.goal_polar()
        if self.sim.collided:
            self.done, self.outcome = True, "collision"
        elif rho <= GOAL_TOL:
            self.done, self.outcome = True, "success"
        elif self.sim.t >= self.spec.t_max:
            self.done, self.outcome = True, "timeout"
        return self.done

    def macro_step(self, a=None, cmd=None, duration=A.T_A):
        """Run primitive ``a`` (or a fixed velocity ``cmd``, for the direct VLA
        controller) for ``duration`` seconds. Returns (reward, done, info)."""
        assert not self.done
        d0 = self.sim.geo_dist()
        n = int(round(duration / DT))
        applied = []
        min_c = 9.9
        for _ in range(n):
            want = A.primitive_cmd(a, self.sim.pose, self.spec.goal, self.path) if cmd is None else np.asarray(cmd, float)
            safe, c = self._cycle(want)
            applied.append(safe)
            min_c = min(min_c, c)
            if self._check_end():
                break
        mean_cmd = np.mean(applied, 0) if applied else np.zeros(3)
        r = self._reward(d0, min_c, mean_cmd, len(applied) * DT)
        self.v_prev = mean_cmd
        self.n_decisions += 1
        self.history.append((self.sim.x, self.sim.y))
        self.last_actions.append(A.NAMES[a] if a is not None else f"vel({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f})")
        if not self.done:
            self.replan()
        self.ret += r
        return r, self.done, {"outcome": self.outcome, "min_clear": min_c}

    def _reward(self, d0, min_c, mean_cmd, dt):
        R = self.R
        d1 = self.sim.geo_dist()
        a = mean_cmd / np.array([ROBOT.v_max, ROBOT.vy_max, ROBOT.w_max])
        r = (R.lam_prog * (d0 - d1)
             - R.lam_col * float(self.sim.collided)
             - R.lam_prox * max(0.0, R.d_safe - min_c)
             - R.lam_smooth * float(np.sum((a - self.a_prev) ** 2))
             - R.lam_time * dt)
        self.a_prev = a
        if self.done:
            r += {"success": R.r_success, "collision": R.r_collision, "timeout": R.r_timeout}[self.outcome]
        return float(r)

    def micro_step(self, cmd, k=2):
        """For the low-level methods (DWA, PPO): k cycles with the same command."""
        d0 = self.sim.geo_dist()
        min_c = 9.9
        applied = []
        for _ in range(k):
            safe, c = self._cycle(np.asarray(cmd, float))
            applied.append(safe); min_c = min(min_c, c)
            if self._check_end():
                break
        mean_cmd = np.mean(applied, 0)
        r = self._reward(d0, min_c, mean_cmd, len(applied) * DT)
        self.v_prev = mean_cmd
        self.ret += r
        return r, self.done, {"outcome": self.outcome}

    # ------------------------------------------------------------ metrics
    def metrics(self):
        succ = self.outcome == "success"
        L = self.sim.path_len
        return {
            "outcome": self.outcome or "running",
            "success": int(succ),
            "collision": int(self.outcome == "collision"),
            "timeout": int(self.outcome == "timeout"),
            "spl": float(succ) * self.spec.geo / max(L, self.spec.geo),
            "path_len": L,
            "geo": self.spec.geo,
            "time": self.sim.t,
            "decisions": self.n_decisions,
            "interventions": self.safety.interventions,
            "intervention_rate": self.safety.interventions / max(self.cycles, 1),
            "violations": self.violations,
            "violations_per_m": (self.violations + int(self.outcome == "collision")) / max(L, 0.5),
            "min_clear": self.min_clear,
            "return": self.ret,
            "collision_kind": self.sim.collision_kind,
        }
