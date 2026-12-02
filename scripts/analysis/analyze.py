#!/usr/bin/env python3
"""Statistics of the benchmark results: means with 95 % confidence intervals
(Wilson for proportions; percentile bootstrap with 10 000 resamples for SPL,
times and rates) and tests against a reference method (Fisher's exact test for
the success and collision rates, Mann-Whitney U for SPL) with Holm's correction.
Everything is computed from results/eval/*/metrics.jsonl.

    python scripts/analysis/analyze.py --ref lexomotion_final

Writes reports/tables/<name>.json and <name>_table.tex.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "results" / "eval"
OUT = ROOT / "reports" / "tables"
SCEN = ["office", "culdesac", "warehouse", "twin"]
SCEN_TXT = {"office": "S1 Office", "culdesac": "S2 Cul-de-sac", "warehouse": "S3 Warehouse", "twin": "S4 Real-room twins"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot(x, B=10000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (B, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def load(name):
    f = EVAL / name / "metrics.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def summarize(ms):
    n = len(ms)
    s = sum(m["success"] for m in ms)
    c = sum(m["collision"] for m in ms)
    out = {"n": n, "SR": s / n if n else np.nan, "SR_ci": wilson(s, n), "COL": c / n if n else np.nan, "COL_ci": wilson(c, n),
           "TO": np.mean([m["timeout"] for m in ms]) if n else np.nan}
    out["SPL"], out["SPL_lo"], out["SPL_hi"] = boot([m["spl"] for m in ms])
    out["Cr"], out["Cr_lo"], out["Cr_hi"] = boot([m["violations_per_m"] for m in ms])
    out["Tg"], out["Tg_lo"], out["Tg_hi"] = boot([m["time"] for m in ms if m["success"]])
    out["INT"], _, _ = boot([m["intervention_rate"] for m in ms])
    for k in ("llm_ms", "rag_ms", "cls_ms", "llm_tokens"):
        v = [m[k] for m in ms if k in m]
        out[k] = float(np.mean(v)) if v else np.nan
    out["dec"] = float(np.mean([m["decisions"] for m in ms])) if n else np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="lexomotion_final", help="reference method of the tests")
    ap.add_argument("--methods", nargs="+", default=None, help="result folders (default: all)")
    ap.add_argument("--labels", default=None, help="JSON {folder: label}")
    ap.add_argument("--name", default="main")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    methods = a.methods or sorted(p.name for p in EVAL.iterdir() if (p / "metrics.jsonl").exists())
    labels = json.loads(a.labels) if a.labels else {}
    data = {m: load(m) for m in methods}
    ref = data.get(a.ref, [])
    rows, tests = [], []
    for sc in SCEN + ["all"]:
        R = [x for x in ref if sc == "all" or x["scenario"] == sc]
        for m in methods:
            M = [x for x in data[m] if sc == "all" or x["scenario"] == sc]
            if not M:
                continue
            s = summarize(M)
            s.update({"method": m, "label": labels.get(m, m), "scenario": sc})
            if m != a.ref and R:
                ks, n1 = sum(x["success"] for x in M), len(M)
                kr, n2 = sum(x["success"] for x in R), len(R)
                s["p_SR"] = stats.fisher_exact([[ks, n1 - ks], [kr, n2 - kr]])[1]
                s["p_SPL"] = stats.mannwhitneyu([x["spl"] for x in M], [x["spl"] for x in R]).pvalue
                tests.append(s)
            rows.append(s)
    # Holm's correction per scenario over all the comparisons with the reference
    for sc in SCEN + ["all"]:
        T = [t for t in tests if t["scenario"] == sc]
        if T:
            for key in ("p_SR", "p_SPL"):
                adj = holm([t[key] for t in T])
                for t, v in zip(T, adj):
                    t[key + "_holm"] = float(v)
    json.dump(rows, open(OUT / f"{a.name}.json", "w"), indent=1, default=float)
    # ---- text table
    for sc in SCEN + ["all"]:
        print(f"\n== {SCEN_TXT.get(sc, 'All scenarios')}")
        for r in rows:
            if r["scenario"] != sc:
                continue
            p = f"  p_SR={r.get('p_SR_holm', float('nan')):.3g} p_SPL={r.get('p_SPL_holm', float('nan')):.3g}" if "p_SR" in r else ""
            print(f"  {r['label']:28s} n={r['n']:3d} SR {100 * r['SR']:5.1f} [{100 * r['SR_ci'][0]:4.1f},{100 * r['SR_ci'][1]:5.1f}]  "
                  f"SPL {r['SPL']:.3f} [{r['SPL_lo']:.3f},{r['SPL_hi']:.3f}]  col {100 * r['COL']:4.1f}  TO {100 * r['TO']:4.1f}  "
                  f"Cr {r['Cr']:.3f}  Tg {r['Tg']:.1f}s  int {r['INT']:.3f}{p}")
    # ---- LaTeX table (per scenario)
    lines = []
    for sc in SCEN:
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{SCEN_TXT[sc]}}}}}\\\\")
        best_sr = max(r["SR"] for r in rows if r["scenario"] == sc)
        best_spl = max(r["SPL"] for r in rows if r["scenario"] == sc)
        for r in rows:
            if r["scenario"] != sc:
                continue
            sig = ""
            if "p_SR_holm" in r and r["p_SR_holm"] < 0.05:
                sig = "$^{*}$"
            sr = f"{100 * r['SR']:.0f} [{100 * r['SR_ci'][0]:.0f}, {100 * r['SR_ci'][1]:.0f}]{sig}"
            spl = f"{r['SPL']:.2f} [{r['SPL_lo']:.2f}, {r['SPL_hi']:.2f}]"
            if r["SR"] == best_sr:
                sr = "\\textbf{" + sr + "}"
            if r["SPL"] == best_spl:
                spl = "\\textbf{" + spl + "}"
            tg = f"{r['Tg']:.0f}" if np.isfinite(r["Tg"]) else "--"
            lines.append(f"\\quad {r['label']} & {sr} & {spl} & {100 * r['COL']:.0f} & {r['Cr']:.3f} & {tg} \\\\")
        lines.append("\\midrule")
    (OUT / f"{a.name}_table.tex").write_text("\n".join(lines[:-1]) + "\n")
    print("\ntables written to", OUT)


if __name__ == "__main__":
    main()
