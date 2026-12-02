#!/usr/bin/env python3
"""Latency per decision of every module, with REAL prompts of the final system:
document search and classifier (GPU and CPU), and the reasoner with 1, 4 and 16
simultaneous requests (1 = one robot). Needs the final model served
(``qwen-r2``) and results/eval/lexomotion_final/tuples_*.jsonl (released raw
results). Writes results/latency.json.

    python scripts/latency_bench.py qwen-r2
"""
import asyncio
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def llm_bench(model, prompts, conc, n=48):
    from lexomotion.llm import Reasoner
    from lexomotion.prompt import SYSTEM
    r = Reasoner(model=model, temperature=0.7)
    lat, toks = [], []
    sem = asyncio.Semaphore(conc)

    async def one(p):
        async with sem:
            outs, u = await r.generate([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}])
            lat.append(u["ms"]); toks.append(u["completion_tokens"])
    t = time.perf_counter()
    await asyncio.gather(*[one(p) for p in prompts[:n]])
    wall = time.perf_counter() - t
    return {"conc": conc, "mean_ms": float(np.mean(lat)), "p95_ms": float(np.percentile(lat, 95)),
            "tokens": float(np.mean(toks)), "throughput_dec_s": n / wall}


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen-r2"
    T = [json.loads(l) for f in sorted(glob.glob(str(ROOT / "results/eval/lexomotion_final/tuples_*.jsonl"))) for l in open(f)]
    if not T:
        sys.exit("results/eval/lexomotion_final/tuples_*.jsonl not found: run scripts/download.py --results first")
    rng = np.random.default_rng(0)
    T = [T[i] for i in rng.choice(len(T), 200, replace=False)]
    prompts = [t["prompt"] for t in T]
    res = {"model": model, "llm": []}
    # document search and classifier
    from lexomotion.classifier import ActionClassifier
    from lexomotion.rag import RAG
    for dev in ("cuda", "cpu"):
        rag = RAG(device=dev); cls = ActionClassifier(ROOT / "runs/loop/r2/cls", device=dev)
        a, b = [], []
        for t in T[:100]:
            t0 = time.perf_counter(); rag.query(t["state_text"]); a.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter(); cls.proba([t["directive"]], [t["state_text"]]); b.append((time.perf_counter() - t0) * 1e3)
        res[f"rag_ms_{dev}"] = float(np.mean(a[5:])); res[f"cls_ms_{dev}"] = float(np.mean(b[5:]))
    for conc in (1, 4, 16):
        res["llm"].append(asyncio.run(llm_bench(model, prompts, conc, n=48 if conc > 1 else 32)))
        print(res["llm"][-1], flush=True)
    json.dump(res, open(ROOT / "results" / "latency.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
