#!/usr/bin/env python3
"""The steps of one round of the dual-reward loop (scripts/run_round.sh runs them in order).

    loop.py adv   --round r                          advantages A_t of the collected tuples (all rounds <= r)
    loop.py cf    --round r                          counterfactual Q of the snapshots (simulator copies)
    loop.py cls   --round r --init PATH --out PATH   path 1: retrain the classifier (A_t > 0)
    loop.py star  --round r --model NAME --cls PATH  path 2a: STaR data (+ rationalisation)
    loop.py grpo  --round r --model NAME --cls PATH  path 2b: GRPO groups (G sampled answers, evaluated)
"""
import argparse
import asyncio
import glob
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LOOP = ROOT / "runs" / "loop"


def collect_dirs(r):
    return [LOOP / f"r{i}" / "collect" for i in range(1, r + 1) if (LOOP / f"r{i}" / "collect").exists()]


def cmd_adv(a):
    from lexomotion.learning import compute_advantages, load_tuples
    T = []
    for i, d in enumerate(collect_dirs(a.round), 1):
        tt = load_tuples(d)
        for t in tt:
            t["round"] = i
        T += tt
    T, r2 = compute_advantages(T)
    out = LOOP / f"r{a.round}"
    with open(out / "tuples_adv.jsonl", "w") as f:
        for t in T:
            f.write(json.dumps({k: t[k] for k in ("round", "scenario", "k", "step", "x", "state_text", "directive", "action",
                                                     "reward", "G", "V", "A", "outcome") if k in t}
                               | ({"prompt": t["prompt"], "response": t["response"]} if "prompt" in t else {})) + "\n")
    pos = sum(t["A"] > 0 for t in T)
    rpos = sum(t["reward"] > 0 for t in T)
    print(f"tuples {len(T)}  R2(V) {r2:.3f}  A>0: {pos} ({pos / len(T):.1%})  R>0 (one-step rule): {rpos} ({rpos / len(T):.1%})")
    json.dump({"n": len(T), "r2_value": r2, "pos_adv": pos, "pos_reward": rpos}, open(out / "adv_info.json", "w"))


# ------------------------------------------------------------------ counterfactuals
def _cf_worker(paths):
    from lexomotion.learning import counterfactual_q, load_snapshot
    res = []
    for p in paths:
        try:
            env, d, step = load_snapshot(p)
            q = counterfactual_q(env)
            res.append({"snap": str(Path(p).relative_to(ROOT)), "scenario": d["scenario"], "k": d["k"], "step": step,
                        "q": q.round(3).tolist()})
        except Exception as e:      # noqa: BLE001
            print("failed", p, e)
    return res


def cmd_cf(a):
    snaps = sorted(glob.glob(str(LOOP / f"r{a.round}" / "collect" / "snaps" / "*.pkl.gz")))
    W = 16
    with mp.get_context("spawn").Pool(W) as pool:
        res = [r for rr in pool.map(_cf_worker, [snaps[i::W] for i in range(W)]) for r in rr]
    with open(LOOP / f"r{a.round}" / "counterfactual.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    q = np.array([r["q"] for r in res])
    from lexomotion import actions as A
    best = np.bincount(q.argmax(1), minlength=A.M)
    print(f"{len(res)} snapshots; best counterfactual action:", {A.DISPLAY_NAMES[i]: int(b) for i, b in enumerate(best)})
    print("mean range of Q across actions:", float((q.max(1) - q.min(1)).mean()))


# ------------------------------------------------------------------ path 1
def cmd_cls(a):
    from lexomotion.classifier import ActionClassifier
    T = [json.loads(l) for l in open(LOOP / f"r{a.round}" / "tuples_adv.jsonl")]
    T = [t for t in T if "directive" in t and t.get("action") is not None]
    if a.rule == "reward":            # one-step rule (ablation): R_t > 0
        P = [t for t in T if t["reward"] > 0]
        w = np.ones(len(P))
    else:                             # positive advantage, weighted (advantage-filtered behaviour cloning)
        P = [t for t in T if t["A"] > 0]
        A_ = np.array([t["A"] for t in P])
        w = np.clip(A_ / (A_.std() + 1e-6), 0.1, 3.0)
    if a.nollm:
        D = [""] * len(P)
    else:
        D = [t["directive"] for t in P]
    S = [t["state_text"] for t in P]
    Y = [t["action"] for t in P]
    # replay of the seed data so that the vocabulary is not forgotten (except without LLM)
    if not a.nollm:
        seed = json.load(open(ROOT / "runs" / "cls_seed" / "directives_seed.json"))
        rng = np.random.default_rng(0)
        for k, ds in seed.items():
            for d in rng.choice(ds, size=min(len(ds), 20), replace=False):
                D.append(d); S.append(S[rng.integers(len(S))] if S else ""); Y.append(int(k)); w = np.append(w, 1.0)
    clf = ActionClassifier(a.init)
    acc = clf.train(D, S, Y, weights=w, epochs=a.epochs, train_top=4 if not a.nollm else 12, lr=2e-5 if not a.nollm else 5e-5)
    clf.save(a.out)
    json.dump({"n": len(Y), "rule": a.rule, "val_acc": acc, "nollm": a.nollm}, open(Path(a.out) / "train_info.json", "w"))
    print("classifier ->", a.out, len(Y), "samples")


# ------------------------------------------------------------------ path 2a: STaR
def _messages_from_snapshot(path, rag):
    from lexomotion.learning import load_snapshot
    env, d, step = load_snapshot(ROOT / path)
    o = env.observe()
    chunks = rag.query(rag.query_from_obs(o))
    return env, o, chunks


def cmd_star(a):
    from lexomotion import actions as A
    from lexomotion.classifier import ActionClassifier
    from lexomotion.llm import Reasoner
    from lexomotion.prompt import SYSTEM, build_messages
    from lexomotion.rag import RAG
    rnd = LOOP / f"r{a.round}"
    T = [json.loads(l) for l in open(rnd / "tuples_adv.jsonl")]
    T = [t for t in T if t["round"] == a.round and "prompt" in t]
    rows = []
    # (a) decisions with a positive advantage from successful episodes
    good = [t for t in T if t["A"] > 0 and t["outcome"] == "success"]
    good.sort(key=lambda t: -t["A"])
    for t in good[: a.n_pos]:
        rows.append({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["prompt"]}],
                     "response": t["response"], "src": "positive", "A": t["A"]})
    # (b) rationalisation: decisions with a negative advantage -> the best counterfactual manoeuvre
    cf = {(c["scenario"], c["k"], c["step"]): c for c in map(json.loads, open(rnd / "counterfactual.jsonl"))}
    neg = [t for t in T if t["A"] <= 0 and (t["scenario"], t["k"], t["step"]) in cf]
    rag = RAG()
    llm = Reasoner(model=a.model, temperature=0.7)
    clf = ActionClassifier(a.cls)

    async def one(t):
        c = cf[(t["scenario"], t["k"], t["step"])]
        q = np.array(c["q"])
        best = int(q.argmax())
        if q[best] - q[t["action"]] < 1.0:          # the decision taken was already almost the best
            return None
        env, o, chunks = _messages_from_snapshot(c["snap"], rag)
        msgs_hint = build_messages(o, chunks, hint=A.ACTIONS[best][4])
        for _ in range(3):                           # STaR: accepted if the classifier grounds it correctly
            outs, _ = await llm.generate(msgs_hint)
            txt, d = outs[0]
            if "directive" in d and int(clf.proba([d["directive"]], [t["state_text"]])[0].argmax()) == best:
                msgs = build_messages(o, chunks)
                return {"messages": msgs, "response": txt, "src": "rationalized", "best": best, "gap": float(q[best] - q[t["action"]])}
        return None

    async def run():
        sem = asyncio.Semaphore(48)
        async def guarded(t):
            async with sem:
                return await one(t)
        return await asyncio.gather(*[guarded(t) for t in neg])
    rat = [r for r in asyncio.run(run()) if r]
    random.Random(0).shuffle(rat)
    rows += rat[: a.n_rat]
    with open(rnd / "star.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"STaR: {sum(r['src'] == 'positive' for r in rows)} positive + {sum(r['src'] == 'rationalized' for r in rows)} rationalised "
          f"(from {len(neg)} negatives with a counterfactual)")


# ------------------------------------------------------------------ path 2b: GRPO
def cmd_grpo(a):
    from lexomotion.classifier import ActionClassifier
    from lexomotion.learning import rollout_value
    from lexomotion.llm import Reasoner
    from lexomotion.prompt import build_messages
    from lexomotion.rag import RAG
    from lexomotion.state import to_text
    rnd = LOOP / f"r{a.round}"
    cfs = [json.loads(l) for l in open(rnd / "counterfactual.jsonl")]
    # critical states: where the choice matters (Q very different across actions)
    cfs = [c for c in cfs if max(c["q"]) - min(c["q"]) > 2.0]
    random.Random(a.round).shuffle(cfs)
    cfs = cfs[: a.n_states]
    rag, clf = RAG(), ActionClassifier(a.cls)
    llm = Reasoner(model=a.model, temperature=1.0)

    async def one(c):
        env, o, chunks = _messages_from_snapshot(c["snap"], rag)
        msgs = build_messages(o, chunks)
        outs, _ = await llm.generate(msgs, n=a.G, temperature=1.0)
        st = to_text(o, compact=True)
        dirs = [d.get("directive", "stop and wait") for _, d in outs]
        acts = clf.proba(dirs, [st] * len(dirs)).argmax(1)
        R = np.array([rollout_value(env, int(x)) for x in acts])
        if R.std() < 1e-3:
            return None
        adv = (R - R.mean()) / (R.std() + 1e-4)
        return {"messages": msgs, "responses": [t for t, _ in outs], "rewards": R.round(3).tolist(), "adv": adv.round(4).tolist(),
                "actions": acts.tolist(), "snap": c["snap"]}

    async def run():
        sem = asyncio.Semaphore(16)
        async def guarded(c):
            async with sem:
                return await one(c)
        return await asyncio.gather(*[guarded(c) for c in cfs])
    groups = [g for g in asyncio.run(run()) if g]
    with open(rnd / "grpo.jsonl", "w") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")
    R = np.array([np.mean(g["rewards"]) for g in groups])
    print(f"GRPO: {len(groups)} useful groups out of {len(cfs)} states (G={a.G}); mean group reward {R.mean():.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["adv", "cf", "cls", "star", "grpo"])
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--init", default=str(ROOT / "runs" / "cls_seed"), help="classifier to start from (cls)")
    ap.add_argument("--out", default=None, help="output classifier (cls)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--rule", default="advantage", choices=["advantage", "reward"])
    ap.add_argument("--nollm", action="store_true", help="classifier without directives (ablation B)")
    ap.add_argument("--model", default="qwen35-4b", help="served model name (star, grpo)")
    ap.add_argument("--cls", default=str(ROOT / "runs" / "cls_seed"), help="classifier (star, grpo)")
    ap.add_argument("--n-pos", dest="n_pos", type=int, default=700)
    ap.add_argument("--n-rat", dest="n_rat", type=int, default=500)
    ap.add_argument("--n-states", dest="n_states", type=int, default=400)
    ap.add_argument("--G", type=int, default=8, help="GRPO group size")
    a = ap.parse_args()
    {"adv": cmd_adv, "cf": cmd_cf, "cls": cmd_cls, "star": cmd_star, "grpo": cmd_grpo}[a.cmd](a)


if __name__ == "__main__":
    main()
