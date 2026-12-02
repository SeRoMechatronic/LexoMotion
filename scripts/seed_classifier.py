#!/usr/bin/env python3
"""Seed classifier (starting point of the loop, and the classifier of ablation D):
BERT fine-tuned ONLY on paraphrases of directives that the LLM itself writes for
every primitive, paired with random states. It uses no interaction with the
environment: it is the "zero-shot" classifier of the system.

Needs the base LLM served as "qwen35-4b" (scripts/serve_llm.sh). The generated
paraphrases are cached in <out>/directives_seed.json (the released seed
classifier includes the file, so the training can be repeated without the LLM).

    python scripts/seed_classifier.py --out runs/cls_seed
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lexomotion import actions as A  # noqa: E402

SCHEMA = {"type": "object", "properties": {"directives": {"type": "array", "items": {"type": "string", "maxLength": 140},
                                                         "minItems": 30, "maxItems": 40}},
          "required": ["directives"]}


async def gen(n_rounds=2):
    from openai import AsyncOpenAI
    from lexomotion.llm import URL
    c = AsyncOpenAI(base_url=URL, api_key="local", timeout=300)
    async def one(a, r):
        name, vx, vy, wz, desc = A.ACTIONS[a]
        prompt = (f"A mobile robot's reasoning module gives one-sentence tactical directives in plain English to an executor. "
                  f"Write 35 different directives that all mean exactly this manoeuvre: '{desc}'. Vary the wording, the length "
                  f"and the justification (obstacles, people, corridors, the goal, the route, being stuck...), as a navigation "
                  f"reasoner would say it. Variation {r + 1}. Return JSON.")
        resp = await c.chat.completions.create(model="qwen35-4b", messages=[{"role": "user", "content": prompt}],
                                               max_tokens=2500, temperature=1.0, seed=100 * a + r,
                                               extra_body={"chat_template_kwargs": {"enable_thinking": False},
                                                           "structured_outputs": {"json": SCHEMA}})
        return a, json.loads(resp.choices[0].message.content)["directives"]
    res = await asyncio.gather(*[one(a, r) for a in range(A.M) for r in range(n_rounds)])
    data = {}
    for a, ds in res:
        data.setdefault(a, []).extend(ds)
    return data


def random_states(n, seed=0):
    """States (compact text) from training episodes driven by random actions."""
    from lexomotion import episodes as EP
    from lexomotion.env import NavEnv
    from lexomotion.state import to_text
    rng = np.random.default_rng(seed)
    out = []
    k = 0
    while len(out) < n:
        sc = EP.FAMILIES[k % 4]
        d = EP.episode_list(sc, "train", 1, offset=900 + k)[0]
        env = NavEnv(EP.build_spec(d), seed=k)
        for _ in range(30):
            if env.done:
                break
            out.append(to_text(env.observe(), compact=True))
            env.macro_step(int(rng.integers(A.M)) if rng.random() < 0.5 else A.FOLLOW_ROUTE)
        k += 1
    return out[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "runs" / "cls_seed"))
    ap.add_argument("--pairs", type=int, default=3, help="random states paired with every directive")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache = out / "directives_seed.json"
    if cache.exists():
        data = {int(k): v for k, v in json.load(open(cache)).items()}
    else:
        data = asyncio.run(gen())
        json.dump(data, open(cache, "w"), indent=1)
    for k in sorted(data):
        data[k] = sorted(set(d.strip() for d in data[k] if len(d.strip()) > 5))
        print(f"{A.DISPLAY_NAMES[k]:18s} {len(data[k])} directives, e.g. {data[k][0]!r}")
    states = random_states(800)
    rng = np.random.default_rng(0)
    D, S, Y = [], [], []
    for k, ds in data.items():
        for d in ds:
            for _ in range(a.pairs):
                D.append(d); S.append(states[rng.integers(len(states))]); Y.append(k)
    from lexomotion.classifier import ActionClassifier
    clf = ActionClassifier()
    acc = clf.train(D, S, Y, epochs=6, train_top=12, lr=3e-5)
    clf.save(out)
    json.dump({"n": len(Y), "val_acc": acc, "per_action": {A.NAMES[k]: len(v) for k, v in data.items()}},
              open(out / "train_info.json", "w"), indent=1)
    print("saved to", out, "- validation accuracy", acc)


if __name__ == "__main__":
    main()
