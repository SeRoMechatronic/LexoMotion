#!/usr/bin/env python3
"""Run the episodes of one method on the 2D benchmark, in parallel.

    python scripts/run_eval.py --method nav2 --no-safety --out results/eval/nav2_nosafety
    python scripts/run_eval.py --method lexomotion --model qwen-r2 --cls runs/loop/r2/cls \
        --out results/eval/lexomotion_final

Methods: ``nav2`` (B1), ``ppo`` (B2), ``route`` (route following, reference) and
``lexomotion`` (variants ``full``, ``norag``, ``nollm`` and ``vla``; ``vla`` is
baseline B3). Writes

    <out>/config.json      the arguments of the run
    <out>/metrics.jsonl    one line per episode
    <out>/tuples_*.jsonl   the decision tuples (x_t, prompt, response, a_t, R_t) (with --record)
    <out>/traj/*.npz       trajectories (with --traj)
"""
import argparse
import asyncio
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def worker(job):
    args, eps, wid = job
    import numpy as np
    from lexomotion import episodes as EP
    from lexomotion.env import NavEnv
    out = Path(args["out"])
    res = []
    ftup = open(out / f"tuples_{wid:02d}.jsonl", "w") if args["record"] else None
    safety = "dynamic" if args.get("safety_dyn") else not args["no_safety"]

    def finish(d, m, env, recs):
        m.update({k: d[k] for k in ("scenario", "split", "k", "map_seed", "ep_seed")})
        m["method"] = args["tag"]
        if args["traj"]:
            (out / "traj").mkdir(exist_ok=True)
            np.savez_compressed(out / "traj" / f"{d['scenario']}_{d['k']:04d}.npz", traj=np.array(env.traj, np.float32),
                                goal=np.array(env.spec.goal), start=np.array(env.spec.start))
        if ftup and recs:
            for i, r in enumerate(recs):
                r.update({"scenario": d["scenario"], "k": d["k"], "step": i, "outcome": m["outcome"]})
                ftup.write(json.dumps(r) + "\n")
        res.append(m)

    if args["method"] == "nav2":
        from lexomotion.baselines.nav2like import run_episode
        for d in eps:
            env = NavEnv(EP.build_spec(d), seed=d["ep_seed"], safety=safety)
            m = run_episode(env); finish(d, m, env, None)
    elif args["method"] == "route":
        from lexomotion import actions as A
        for d in eps:
            env = NavEnv(EP.build_spec(d), seed=d["ep_seed"], safety=safety)
            while not env.done:
                env.macro_step(a=A.FOLLOW_ROUTE)
            finish(d, env.metrics(), env, None)
    elif args["method"] == "ppo":
        from lexomotion.baselines.ppo import PPOPolicy
        pol = PPOPolicy(args["ppo_model"])
        for d in eps:
            env = NavEnv(EP.build_spec(d), seed=d["ep_seed"], safety=safety)
            m = pol.run_episode(env); finish(d, m, env, None)
    else:
        import torch
        torch.set_num_threads(2)
        from lexomotion.agent import AgentCfg, LexoMotionAgent, run_episode
        from lexomotion.classifier import ActionClassifier
        from lexomotion.llm import Reasoner
        from lexomotion.rag import RAG
        aux = os.environ.get("LEXOMOTION_AUX_DEVICE", "cuda")      # cpu: leaves the whole GPU to vLLM
        rag = RAG(device=aux) if args["variant"] in ("full", "vla") else None
        cls = ActionClassifier(args["cls"], device=aux) if args["variant"] != "vla" else None
        llm = Reasoner(model=args["model"], temperature=args["temp"]) if args["variant"] != "nollm" else None

        async def one(d, sem):
            async with sem:
                rng = np.random.default_rng(d["ep_seed"] + 17)
                cfg = AgentCfg(variant=args["variant"], explore_eps=args["eps"], sample_cls=args["sample"],
                               llm_temperature=args["temp"])
                ag = LexoMotionAgent(cfg, llm, cls, rag, rng)
                env = NavEnv(EP.build_spec(d), seed=d["ep_seed"], safety=safety)
                cb = None
                if args["snap"] > 0:
                    from lexomotion.learning import save_snapshot
                    (out / "snaps").mkdir(exist_ok=True)
                    srng = np.random.default_rng(d["ep_seed"] + 99)
                    def cb(e, step):
                        if step > 0 and srng.random() < args["snap"]:
                            save_snapshot(e, d, step, out / "snaps" / f"{d['scenario']}_{d['k']:04d}_{step:04d}.pkl.gz")
                m, recs = await run_episode(ag, env, record=args["record"], on_decision=cb)
                lat = [r.get("lat", {}) for r in recs]
                for key in ("rag_ms", "llm_ms", "cls_ms"):
                    v = [l[key] for l in lat if key in l]
                    m[key] = float(np.mean(v)) if v else 0.0
                m["llm_tokens"] = float(np.mean([r.get("llm_tokens", 0) for r in recs])) if recs else 0
                m["parse_errors"] = int(sum(1 for r in recs if r.get("parse_error")))
                finish(d, m, env, recs)

        async def main():
            sem = asyncio.Semaphore(args["conc"])
            await asyncio.gather(*[one(d, sem) for d in eps])
        asyncio.run(main())
    if ftup:
        ftup.close()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="lexomotion", choices=["nav2", "ppo", "lexomotion", "route"])
    ap.add_argument("--variant", default="full", choices=["full", "norag", "nollm", "vla"])
    ap.add_argument("--scenarios", nargs="+", default=["office", "culdesac", "warehouse", "twin"])
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=100, help="episodes per scenario")
    ap.add_argument("--offset", type=int, default=0, help="index of the first episode")
    ap.add_argument("--workers", type=int, default=8, help="worker processes")
    ap.add_argument("--conc", type=int, default=12, help="concurrent episodes per worker (LexoMotion)")
    ap.add_argument("--cls", default=str(ROOT / "runs" / "cls_seed"), help="grounding classifier")
    ap.add_argument("--model", default="qwen35-4b", help="served model name of the reasoner")
    ap.add_argument("--ppo-model", default=str(ROOT / "runs" / "ppo" / "final.zip"))
    ap.add_argument("--eps", type=float, default=0.0, help="epsilon-greedy exploration (data collection)")
    ap.add_argument("--sample", action="store_true", help="sample the primitive from the classifier softmax")
    ap.add_argument("--temp", type=float, default=0.7, help="LLM sampling temperature")
    ap.add_argument("--no-safety", action="store_true", help="disable the safety filter")
    ap.add_argument("--safety-dyn", action="store_true", help="v2 filter with velocity estimates of moving obstacles")
    ap.add_argument("--record", action="store_true", help="store the decision tuples")
    ap.add_argument("--snap", type=float, default=0.0, help="probability of saving a simulator snapshot per decision")
    ap.add_argument("--traj", action="store_true", help="store the trajectories")
    ap.add_argument("--tag", default=None, help="method name written into the metrics")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from lexomotion import episodes as EP
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    args = vars(a) | {"tag": a.tag or (a.method if a.method != "lexomotion" else f"lexomotion_{a.variant}")}
    eps = [d for s in a.scenarios for d in EP.episode_list(s, a.split, a.n, a.offset)]
    W = max(1, min(a.workers, len(eps)))
    chunks = [eps[i::W] for i in range(W)]
    json.dump(args | {"n_episodes": len(eps), "started": time.strftime("%F %T")}, open(out / "config.json", "w"), indent=1)
    t = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(W) as pool:
        allres = [m for r in pool.map(worker, [(args, c, i) for i, c in enumerate(chunks)]) for m in r]
    with open(out / "metrics.jsonl", "w") as f:
        for m in sorted(allres, key=lambda m: (m["scenario"], m["k"])):
            f.write(json.dumps(m) + "\n")
    import numpy as np
    print(f"{args['tag']}: {len(allres)} episodes in {time.time() - t:.0f} s")
    for s in a.scenarios:
        ms = [m for m in allres if m["scenario"] == s]
        if ms:
            print(f"  {s:10s} SR {np.mean([m['success'] for m in ms]):.2f}  SPL {np.mean([m['spl'] for m in ms]):.3f}  "
                  f"col {np.mean([m['collision'] for m in ms]):.2f}  to {np.mean([m['timeout'] for m in ms]):.2f}  "
                  f"interv {np.mean([m['intervention_rate'] for m in ms]):.3f}")


if __name__ == "__main__":
    main()
