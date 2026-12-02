"""Learn stage: the dual-reward loop.

Every decision is stored as a tuple tau_t = (x_t, prompt_t, response_t, a_t, R_t)
by ``scripts/run_eval.py --record``.

Routing criterion. With a time penalty, the one-step reward R_t is noisy, and
almost every correct but slow manoeuvre (turning, waiting for a person) gets a
negative R_t; moreover, retraining the classifier on its own greedy choices
teaches it nothing. The loop therefore uses the ADVANTAGE

    A_t = G_t - V(x_t),   G_t = sum_k gamma^k R_{t+k},

with V fitted on all the tuples, and SAMPLED actions (exploration) during data
collection: A_t > 0 -> path 1 (classifier, advantage-filtered behaviour
cloning); A_t <= 0 -> path 2 (language model: STaR with rationalisation, then
GRPO).
"""
from __future__ import annotations

import glob
import gzip
import json
import pickle
from pathlib import Path

import numpy as np

from . import actions as A

GAMMA = 0.9


# ------------------------------------------------------------------ tuples
def load_tuples(dirs):
    T = []
    for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
        for f in sorted(glob.glob(str(Path(d) / "tuples_*.jsonl"))):
            T += [json.loads(l) for l in open(f)]
    return T


def returns_to_go(T, gamma=GAMMA):
    by_ep = {}
    for t in T:
        by_ep.setdefault((t["scenario"], t["k"], t.get("round", 0)), []).append(t)
    for ep in by_ep.values():
        ep.sort(key=lambda t: t["step"])
        G = 0.0
        for t in reversed(ep):
            G = t["reward"] + gamma * G
            t["G"] = G
    return T


def fit_value(T, epochs=60, seed=0):
    """V(x) ~ G with a small MLP (a critic used ONLY for the loop's advantage)."""
    import torch
    torch.manual_seed(seed)
    X = torch.tensor(np.array([t["x"] for t in T], np.float32))
    y = torch.tensor(np.array([t["G"] for t in T], np.float32))
    mu, sd = float(y.mean()), float(y.std() + 1e-6)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, 128),
                              torch.nn.ReLU(), torch.nn.Linear(128, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    n = len(T)
    perm = torch.randperm(n); nv = n // 10
    va, tr = perm[:nv], perm[nv:]
    for ep in range(epochs):
        for b in torch.split(tr[torch.randperm(len(tr))], 512):
            loss = ((net(X[b]).squeeze(-1) - (y[b] - mu) / sd) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(X).squeeze(-1) * sd + mu
        r2 = 1 - float(((pred[va] - y[va]) ** 2).mean() / y[va].var())
    return pred.numpy(), r2


def compute_advantages(T):
    returns_to_go(T)
    V, r2 = fit_value(T)
    for t, v in zip(T, V):
        t["V"] = float(v)
        t["A"] = float(t["G"] - v)
    return T, r2


# ------------------------------------------------------------------ snapshots
def save_snapshot(env, d, step, path):
    spec = env.spec
    env.spec = None; env.sim.spec = None; g = env.sim.g; env.sim.g = None
    try:
        blob = pickle.dumps({"env": env, "ep": d, "step": step}, protocol=pickle.HIGHEST_PROTOCOL)
    finally:
        env.spec = spec; env.sim.spec = spec; env.sim.g = g
    with gzip.open(path, "wb", compresslevel=3) as f:
        f.write(blob)


def load_snapshot(path):
    """Load a simulator snapshot written by :func:`save_snapshot`. Snapshots are
    pickles: only load files that you produced yourself."""
    from . import episodes as EP
    with gzip.open(path, "rb") as f:
        s = pickle.loads(f.read())
    spec = EP.build_spec(s["ep"])
    env = s["env"]
    env.spec = spec; env.sim.spec = spec; env.sim.g = spec.grid
    return env, s["ep"], s["step"]


# ------------------------------------------------------------------ counterfactuals
def rollout_value(env, first_action, H=5, gamma=GAMMA, cont="SEGUIR_RUTA", cmd=None):
    """Discounted return of taking ``first_action`` (or the velocity ``cmd``) and
    then H-1 macro-actions of the continuation policy, on a COPY of the environment."""
    e = env.clone()
    G, g = 0.0, 1.0
    for h in range(H):
        if e.done:
            break
        if h == 0:
            r, _, _ = e.macro_step(a=first_action, cmd=cmd)
        else:
            r, _, _ = e.macro_step(a=A.IDX[cont])
        G += g * r; g *= gamma
    return G


def counterfactual_q(env, H=5):
    return np.array([rollout_value(env, a, H) for a in range(A.M)])
