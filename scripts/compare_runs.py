#!/usr/bin/env python3
"""Compare a new evaluation run with a published one, episode by episode.

    python scripts/run_eval.py --method route --tag route_only --out /tmp/route_only
    python scripts/compare_runs.py results/eval/route_only /tmp/route_only

The methods without a language model (Nav2-like, route following, PPO) are
deterministic, so every metric must match. With a language model served by vLLM
the decisions can differ slightly (batching changes the floating-point order), so
compare the aggregated metrics with scripts/analysis/analyze.py instead.
"""
import argparse
import json
import math
import sys


def load(d):
    return {(m["scenario"], m["k"]): m for m in map(json.loads, open(f"{d}/metrics.jsonl"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("published")
    ap.add_argument("new")
    ap.add_argument("--rel-tol", type=float, default=1e-9)
    ap.add_argument("--ignore", nargs="*", default=["method"], help="keys not compared")
    a = ap.parse_args()
    ref, new = load(a.published), load(a.new)
    missing = sorted(set(ref) - set(new))
    bad = []
    for key in sorted(set(ref) & set(new)):
        r, n = ref[key], new[key]
        for k in r.keys() - set(a.ignore):
            x, y = r[k], n.get(k)
            ok = (math.isclose(x, y, rel_tol=a.rel_tol, abs_tol=1e-12) if isinstance(x, float) and isinstance(y, (int, float))
                  else x == y)
            if not ok:
                bad.append((key, k, x, y))
    print(f"{len(set(ref) & set(new))} episodes compared, {len(missing)} not in the new run, {len(bad)} differences")
    for b in bad[:20]:
        print("  ", *b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
