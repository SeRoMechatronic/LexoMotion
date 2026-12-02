#!/usr/bin/env python3
"""Episodes in the Isaac Sim twin of a real room (virtual robot, real time).

Needs the twin running with the virtual robot, the bridge (isaac/ros_bridge.py)
and, for LexoMotion, the final model served (see isaac/README.md).

    python isaac/run_isaac_eval.py --room lab_twin --method lexomotion \
        --model qwen-r2 --cls runs/loop/r2/cls --n 20 --out results/isaac/lab_lexomotion

The episodes are the same for every method: a start and a goal sampled on the 2D
map of the twin with fixed seeds, without pedestrians or domain randomisation.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lexomotion import actions as A, maps, sim2d  # noqa: E402
from lexomotion.env import NavEnv  # noqa: E402
from lexomotion.isaac_env import BridgeClient, IsaacSim  # noqa: E402


def episodes(room, n, seed0=300000):
    g = maps.twin(room)
    out = []
    k = 0
    while len(out) < n:
        spec = sim2d.make_episode(g, seed0 + k, "twin", n_peds=(0, 0), boxes=(0, 0), dmin=4.0, dmax=12.0,
                                  domain_rand=False)
        out.append((k, spec))
        k += 1
    return out


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--room", required=True, choices=maps.TWINS)
    ap.add_argument("--method", choices=["nav2", "route", "lexomotion"], required=True)
    ap.add_argument("--variant", default="full")
    ap.add_argument("--model", default="qwen35-4b")
    ap.add_argument("--cls", default=str(ROOT / "runs" / "cls_seed"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    client = BridgeClient(a.port)
    agent = None
    if a.method == "lexomotion":
        from lexomotion.agent import AgentCfg, LexoMotionAgent
        from lexomotion.classifier import ActionClassifier
        from lexomotion.llm import Reasoner
        from lexomotion.rag import RAG
        agent = LexoMotionAgent(AgentCfg(variant=a.variant), Reasoner(model=a.model), ActionClassifier(a.cls),
                                RAG() if a.variant in ("full", "vla") else None)
    fm = open(out / "metrics.jsonl", "a")
    ft = open(out / "tuples.jsonl", "a")
    done = {json.loads(l)["k"] for l in open(out / "metrics.jsonl")} if (out / "metrics.jsonl").stat().st_size else set()
    for k, spec in episodes(a.room, a.n):
        if k in done:
            continue
        sim = IsaacSim(spec, client)
        if not sim.placed:
            print(f"episode {k}: the robot does not fit at the start (a chair of the twin); skipped", flush=True)
            continue
        env = NavEnv(spec, safety=(a.method != "nav2"), sim=sim)
        t0 = time.time()
        recs = []
        think_total = 0.0
        if a.method == "nav2":
            from lexomotion.baselines.nav2like import Nav2Like
            pol = Nav2Like()
            while not env.done:
                cmd, kk = pol.act(env)
                env.micro_step(cmd, kk)
        elif a.method == "route":
            while not env.done:
                env.macro_step(a=A.FOLLOW_ROUTE)
        else:
            while not env.done:
                sim.stop()                                  # think at rest
                t_think = time.monotonic()
                act, cmd, rec = await agent.decide(env)
                dt_think = time.monotonic() - t_think
                think_total += dt_think
                sim.t0 += dt_think          # the episode clock does not run while thinking (as in 2D)
                r, _, _ = env.macro_step(a=act, cmd=cmd)
                rec["reward"] = r
                recs.append(rec)
        sim.stop()
        m = env.metrics()
        m.update({"k": k, "room": a.room, "method": a.tag or a.method, "wall_s": time.time() - t0,
                  "drive_time": sim.drive_time, "think_s": float(think_total)})
        if recs:
            for key in ("rag_ms", "llm_ms", "cls_ms"):
                v = [r["lat"][key] for r in recs if key in r.get("lat", {})]
                m[key] = float(np.mean(v)) if v else 0.0
        np.savez_compressed(out / f"traj_{k:03d}.npz", traj=np.array(env.traj, np.float32), goal=np.array(spec.goal),
                            start=np.array(spec.start))
        fm.write(json.dumps(m) + "\n"); fm.flush()
        for i, r in enumerate(recs):
            ft.write(json.dumps(r | {"k": k, "step": i}) + "\n")
        ft.flush()
        print(f"episode {k}: {m['outcome']} SPL {m['spl']:.2f} t {m['time']:.0f}s ({m['decisions']} decisions)", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
