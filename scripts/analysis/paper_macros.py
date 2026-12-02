#!/usr/bin/env python3
"""Every number quoted in the text of the paper, as LaTeX macros computed from
results/ and runs/: reports/tables/macros.tex. Usage in LaTeX:
\\res{method}{scenario}{metric} (e.g. \\res{lexomotionfinal}{all}{SR}) and
single macros (\\NEpisodesPerCell, \\LoopATuples, ...).

    python scripts/analysis/paper_macros.py

The loop macros need the loop data (python scripts/download.py --groups loop).
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import load, summarize  # noqa: E402

OUT = ROOT / "reports" / "tables" / "macros.tex"
SCEN = ["office", "culdesac", "warehouse", "twin", "all"]


def key(s):
    return re.sub(r"[^a-zA-Z]", "", s)


def fmt(v, kind):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return {"pct": f"{100 * v:.1f}", "pct0": f"{100 * v:.0f}", "f2": f"{v:.2f}", "f3": f"{v:.3f}", "f1": f"{v:.1f}",
            "int": f"{int(round(v))}", "ms": f"{v:.0f}"}[kind]


def main():
    lines = [r"\makeatletter", r"\newcommand{\res}[3]{\@ifundefined{r@#1@#2@#3}{\textbf{??}}{\@nameuse{r@#1@#2@#3}}}", r"\makeatother"]
    def define(m, sc, metric, val):
        lines.append(rf"\expandafter\def\csname r@{key(m)}@{sc}@{metric}\endcsname{{{val}}}")
    methods = sorted(p.parent.name for p in (ROOT / "results" / "eval").glob("*/metrics.jsonl"))
    n_cell = None
    for m in methods:
        data = load(m)
        for sc in SCEN:
            x = [r for r in data if sc == "all" or r["scenario"] == sc]
            if not x:
                continue
            s = summarize(x)
            if sc == "office" and n_cell is None:
                n_cell = s["n"]
            define(m, sc, "N", s["n"])
            define(m, sc, "SR", fmt(s["SR"], "pct"))
            define(m, sc, "SRlo", fmt(s["SR_ci"][0], "pct")); define(m, sc, "SRhi", fmt(s["SR_ci"][1], "pct"))
            define(m, sc, "SPL", fmt(s["SPL"], "f3"))
            define(m, sc, "SPLlo", fmt(s["SPL_lo"], "f3")); define(m, sc, "SPLhi", fmt(s["SPL_hi"], "f3"))
            define(m, sc, "COL", fmt(s["COL"], "pct")); define(m, sc, "TO", fmt(s["TO"], "pct"))
            define(m, sc, "Cr", fmt(s["Cr"], "f3")); define(m, sc, "Tg", fmt(s["Tg"], "f1"))
            define(m, sc, "INT", fmt(s["INT"], "pct"))
            for k in ("llm_ms", "rag_ms", "cls_ms", "llm_tokens"):
                if np.isfinite(s.get(k, np.nan)):
                    define(m, sc, key(k), fmt(s[k], "ms" if k != "rag_ms" and k != "cls_ms" else "f1"))
            define(m, sc, "dec", fmt(s["dec"], "f1"))
    # tests (from analyze.py --name main, run by make_tables.py)
    tf = ROOT / "reports" / "tables" / "main.json"
    if tf.exists():
        for r in json.load(open(tf)):
            if "p_SR_holm" in r:
                fp = lambda v: "<0.001" if v < 0.001 else f"={v:.3f}" if v < 0.1 else f"={v:.2f}"
                define(r["method"], r["scenario"], "pSR", fp(r["p_SR_holm"]))
                define(r["method"], r["scenario"], "pSPL", fp(r["p_SPL_holm"]))
    lines.append(rf"\newcommand{{\NEpisodesPerCell}}{{{n_cell or '??'}}}")
    lines.append(rf"\newcommand{{\NEpisodesTotal}}{{{4 * (n_cell or 0) or '??'}}}")
    # PPO
    cfg = ROOT / "runs" / "ppo" / "config.json"
    steps = json.load(open(cfg))["steps"] if cfg.exists() else None
    ppo_steps = f"{steps / 1e6:.0f}\\,M" if steps else "??"
    lines.append(rf"\newcommand{{\PPOSteps}}{{{ppo_steps}}}")
    # learning loop
    for r in range(1, 6):
        d = ROOT / "runs" / "loop" / f"r{r}"
        if not d.exists():
            continue
        R = "ABCDE"[r - 1]
        if (d / "adv_info.json").exists():
            a = json.load(open(d / "adv_info.json"))
            lines += [rf"\newcommand{{\Loop{R}Tuples}}{{{a['n']:,}}}".replace(",", "\\,"),
                      rf"\newcommand{{\Loop{R}PosAdv}}{{{100 * a['pos_adv'] / a['n']:.1f}}}",
                      rf"\newcommand{{\Loop{R}PosRew}}{{{100 * a['pos_reward'] / a['n']:.1f}}}",
                      rf"\newcommand{{\Loop{R}RtwoV}}{{{a['r2_value']:.2f}}}"]
        cm = d / "collect" / "metrics.jsonl"
        if cm.exists():
            ms = [json.loads(l) for l in open(cm)]
            lines += [rf"\newcommand{{\Loop{R}Episodes}}{{{len(ms)}}}",
                      rf"\newcommand{{\Loop{R}TrainSR}}{{{100 * np.mean([m['success'] for m in ms]):.1f}}}"]
        snaps = glob.glob(str(d / "collect" / "snaps" / "*.pkl.gz"))
        if not snaps and (d / "counterfactual.jsonl").exists():      # one counterfactual row per snapshot
            snaps = open(d / "counterfactual.jsonl").readlines()
        lines.append(rf"\newcommand{{\Loop{R}Snaps}}{{{len(snaps)}}}")
        st = d / "star.jsonl"
        if st.exists():
            rows = [json.loads(l) for l in open(st)]
            lines += [rf"\newcommand{{\Loop{R}StarPos}}{{{sum(r['src'] == 'positive' for r in rows)}}}",
                      rf"\newcommand{{\Loop{R}StarRat}}{{{sum(r['src'] == 'rationalized' for r in rows)}}}"]
            sl = d / "star.log"
            if sl.exists():
                mm = re.search(r"(?:de|from) (\d+) (?:negativas|negatives)", sl.read_text())
                if mm:
                    lines.append(rf"\newcommand{{\Loop{R}StarNeg}}{{{mm.group(1)}}}")
        gr = d / "grpo.jsonl"
        if gr.exists():
            G = [json.loads(l) for l in open(gr)]
            lines.append(rf"\newcommand{{\Loop{R}GrpoGroups}}{{{len(G)}}}")
            lines.append(rf"\newcommand{{\Loop{R}GrpoDistinct}}{{{np.mean([len(set(g['actions'])) for g in G]):.1f}}}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} macros written to {OUT}")


if __name__ == "__main__":
    main()
