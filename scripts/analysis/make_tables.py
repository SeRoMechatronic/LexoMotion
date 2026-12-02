#!/usr/bin/env python3
"""The LaTeX tables of the paper, computed from results/eval:
reports/tables/main_table.tex (Table: benchmark results), ablation_table.tex and
loop_table.tex (stages of the learning loop).

    python scripts/analysis/make_tables.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import load, summarize  # noqa: E402

T = ROOT / "reports" / "tables"
M = json.load(open(ROOT / "results" / "methods.json"))
MAIN = ["lexomotion_final", "nav2_nosafety", "nav2_safety", "ppo", "ppo_safety", "lexomotion_vla", "route_only"]


def main():
    T.mkdir(parents=True, exist_ok=True)
    have = [m for m in MAIN if (ROOT / "results" / "eval" / m / "metrics.jsonl").exists()]
    labels = {m: M[m]["label"] for m in have}
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "analyze.py"), "--ref", "lexomotion_final",
                    "--methods", *have, "--labels", json.dumps(labels), "--name", "main"], check=True, capture_output=True)
    # ablation (all scenarios)
    rows = [("LexoMotion (ours, full)", "lexomotion_final", "\\checkmark", "\\checkmark", "\\checkmark", "\\checkmark"),
            ("A: w/o RAG", "lexomotion_norag", "--", "\\checkmark", "\\checkmark", "\\checkmark"),
            ("B: w/o reasoner", "lexomotion_nollm", "--", "--", "\\checkmark", "\\checkmark"),
            ("C: w/o classifier (direct VLA)", "lexomotion_vla", "\\checkmark", "\\checkmark", "--", "--"),
            ("D: w/o loop (zero-shot)", "lexomotion_zeroshot", "\\checkmark", "\\checkmark", "\\checkmark", "--"),
            ("Route following (reference)", "route_only", "--", "--", "--", "--")]
    out = []
    for lab, d, *flags in rows:
        x = load(d)
        if not x:
            continue
        s = summarize(x)
        out.append(f"{lab} & {' & '.join(flags)} & {100 * s['SR']:.1f} & {s['SPL']:.3f} & {100 * s['COL']:.1f} \\\\")
    (T / "ablation_table.tex").write_text("\n".join(out) + "\n")
    # stages of the loop
    stages = [("Seed classifier + base LLM (zero-shot)", "lexomotion_zeroshot"),
              ("Path 1 only, $\\mathcal{R}_t>0$ rule (round 1)", "stage_rule_reward"),
              ("Path 1 only, advantage rule (round 1)", "stage_rule_adv"),
              ("Path 1 only, advantage rule (round 2)", "stage_clsonly"),
              ("Paths 1 + 2, round 1", "stage_r1_full"),
              ("Paths 1 + 2, round 2 (final)", "lexomotion_final")]
    out = []
    for lab, d in stages:
        x = load(d)
        if not x:
            continue
        s = summarize(x)
        out.append(f"{lab} & {s['n']} & {100 * s['SR']:.1f} [{100 * s['SR_ci'][0]:.1f}, {100 * s['SR_ci'][1]:.1f}] & "
                   f"{s['SPL']:.3f} & {100 * s['COL']:.1f} & {100 * s['TO']:.1f} \\\\")
    (T / "loop_table.tex").write_text("\n".join(out) + "\n")
    print("tables written to", T)


if __name__ == "__main__":
    main()
