#!/usr/bin/env python3
"""Results in the Isaac Sim twins -> reports/tables/macros_isaac.tex and
isaac_table.tex. A feasible episode is one that at least one method completed
(the others may be blocked by chairs or stools of the twin, which are not in the
2D map).

    python scripts/analysis/isaac_summary.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "isaac"
ROOMS = [("lab", "Laboratory twin"), ("dining", "Dining-hall twin")]
METH = [("nav2", "Nav2-like (B1)"), ("route", "Route following (ref.)"), ("lexomotion", "LexoMotion (ours)")]


def load(room, m):
    f = R / f"{room}_{m}" / "metrics.jsonl"
    return {json.loads(l)["k"]: json.loads(l) for l in open(f)} if f.exists() else {}


def main():
    lines, rows = [], []
    lines.append(r"\makeatletter\newcommand{\isr}[3]{\@ifundefined{i@#1@#2@#3}{\textbf{??}}{\@nameuse{i@#1@#2@#3}}}\makeatother")
    for room, title in ROOMS:
        data = {m: load(room, m) for m, _ in METH}
        common = set.intersection(*[set(d) for d in data.values() if d]) if any(data.values()) else set()
        feas = {k for k in common if any(data[m][k]["success"] for m, _ in METH if data[m])}
        for m, lab in METH:
            d = data[m]
            if not d:
                continue
            ks = sorted(common)
            x = [d[k] for k in ks]
            sr = np.mean([r["success"] for r in x]); spl = np.mean([r["spl"] for r in x])
            col = np.mean([r["collision"] for r in x])
            srf = np.mean([d[k]["success"] for k in feas]) if feas else np.nan
            succ = [r for r in x if r["success"]]
            tg = np.mean([r["time"] for r in succ]) if succ else np.nan
            wall = np.mean([r["wall_s"] for r in succ]) if succ else np.nan
            think = np.mean([r.get("think_s", 0) for r in succ]) if succ else np.nan
            dec = np.mean([r["decisions"] for r in succ]) if succ else np.nan
            vals = {"n": len(x), "SR": 100 * sr, "SRf": 100 * srf, "nf": len(feas), "SPL": spl, "COL": 100 * col, "Tg": tg,
                    "wall": wall, "think": think, "dec": dec}
            for k, v in vals.items():
                lines.append(rf"\expandafter\def\csname i@{room}@{m}@{k}\endcsname{{{v:.0f}}}" if k in ("n", "nf") else
                             rf"\expandafter\def\csname i@{room}@{m}@{k}\endcsname{{{v:.2f}}}" if k == "SPL" else
                             rf"\expandafter\def\csname i@{room}@{m}@{k}\endcsname{{{v:.1f}}}")
            rows.append(f"{title if m == 'nav2' else ''} & {lab} & {len(x)} & {100 * sr:.0f} & {100 * srf:.0f} & {spl:.2f} & {100 * col:.0f} & "
                        f"{tg:.0f} & {wall:.0f} \\\\")
            print(room, m, {k: round(v, 2) for k, v in vals.items()})
        rows.append("\\midrule")
    out = ROOT / "reports" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "macros_isaac.tex").write_text("\n".join(lines) + "\n")
    (out / "isaac_table.tex").write_text("\n".join(rows[:-1]) + "\n")
    print("written", out / "isaac_table.tex")


if __name__ == "__main__":
    main()
