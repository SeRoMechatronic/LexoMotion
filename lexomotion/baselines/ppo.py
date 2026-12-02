"""Baseline B2 (end-to-end reinforcement learning): PPO mapping the state
(G4 sectors, relative goal, previous velocity, memory: the same information as
every other method) directly to continuous velocities (vx, vy, wz) at 10 Hz,
with the same reward. It runs without the safety filter (end to end), as in the
literature; it is also evaluated with the filter to isolate the decision layer.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .. import episodes as EP
from ..env import NavEnv
from ..robot import ROBOT
from ..state import DIM

SCALE = np.array([ROBOT.v_max, ROBOT.vy_max, ROBOT.w_max], np.float32)
K = 2                     # 10 Hz


class PPOEnv(gym.Env):
    def __init__(self, rank=0, families=EP.FAMILIES, safety=False, reward_scale=0.1):
        self.observation_space = gym.spaces.Box(-3, 3, (DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (3,), np.float32)
        self.rank, self.families, self.safety, self.rs = rank, families, safety, reward_scale
        self.count = 0
        self.env = None

    def reset(self, seed=None, options=None):
        k = self.rank * 1_000_000 + self.count
        self.count += 1
        fam = self.families[k % len(self.families)]
        d = EP.episode_list(fam, "train", 1, offset=k)[0]
        self.env = NavEnv(EP.build_spec(d), seed=k, safety=self.safety)
        self.t_plan = 0.0
        return self.env.observe().vector(), {}

    def step(self, action):
        e = self.env
        if e.sim.t - self.t_plan >= 1.0:
            e.replan(); self.t_plan = e.sim.t
        cmd = np.clip(action, -1, 1) * SCALE
        r, done, info = e.micro_step(cmd, K)
        obs = e.observe().vector()
        trunc = False
        if done:
            info = dict(info) | {"metrics": e.metrics()}
        return obs, r * self.rs, done, trunc, info


class PPOPolicy:
    def __init__(self, path):
        from stable_baselines3 import PPO
        self.model = PPO.load(path, device="cpu")

    def run_episode(self, env):
        t_plan = -9.0
        while not env.done:
            if env.sim.t - t_plan >= 1.0:
                env.replan(); t_plan = env.sim.t
            a, _ = self.model.predict(env.observe().vector(), deterministic=True)
            env.micro_step(np.clip(a, -1, 1) * SCALE, K)
        return env.metrics()
