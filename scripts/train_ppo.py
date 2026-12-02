#!/usr/bin/env python3
"""Train baseline B2 (PPO) on the TRAINING maps of the four scenario families
(CPU only).

    python scripts/train_ppo.py --steps 8000000 --seed 0
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make(rank):
    def f():
        from lexomotion.baselines.ppo import PPOEnv
        from stable_baselines3.common.monitor import Monitor
        return Monitor(PPOEnv(rank=rank), info_keywords=())
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=8_000_000)
    ap.add_argument("--envs", type=int, default=20, help="parallel environments (their seeds depend on it)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs" / "ppo"))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    venv = SubprocVecEnv([make(a.seed * 1000 + i) for i in range(a.envs)], start_method="spawn")
    venv = VecMonitor(venv, str(out / "monitor"))
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=2048, n_epochs=10, learning_rate=3e-4, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.005, policy_kwargs=dict(net_arch=[256, 256]),
                seed=a.seed, device="cpu", verbose=1, tensorboard_log=str(out / "tb"))
    model.learn(total_timesteps=a.steps, callback=CheckpointCallback(500_000, str(out / "ckpt")))
    model.save(out / "final.zip")
    json.dump(vars(a), open(out / "config.json", "w"))


if __name__ == "__main__":
    main()
