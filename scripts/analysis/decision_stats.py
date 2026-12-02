#!/usr/bin/env python3
"""Statistics of the decisions (from the test tuples) -> reports/tables/macros_extra.tex

* fraction of directives that copy one manoeuvre of the catalogue word for word;
* how often the classifier runs ANOTHER primitive than the one named literally
  (a state-conditioned correction by the classifier), and the most common pairs;
* documents returned by the document search;
* mean length of the answer.

Needs the raw results (python scripts/download.py --groups results).
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lexomotion import actions as A  # noqa: E402

CANON = {a[4].lower(): i for i, a in enumerate(A.ACTIONS)}
# the phrases of the system prompt (the same manoeuvres, as the model writes them)
CANON.update({"drive forward fast": 0, "drive forward slowly": 1, "arc forward turning left": 2, "arc forward turning right": 3,
              "strafe sideways left": 4, "strafe sideways right": 5, "stop and wait": 6, "back up while turning": 7,
              "rotate in place to face the goal": 8, "follow the planned route on the robot's own map": 9})


def stats(d):
    T = [json.loads(l) for f in glob.glob(str(ROOT / "results" / "eval" / d / "tuples_*.jsonl")) for l in open(f)]
    T = [t for t in T if "directive" in t and t.get("directive")]
    if not T:
        return None
    canon = [CANON.get(t["directive"].strip().rstrip(".").lower()) for t in T]
    is_c = np.array([c is not None for c in canon])
    over = [(c, t["action"]) for c, t in zip(canon, T) if c is not None and c != t["action"]]
    rag = collections.Counter(s for t in T for s in t.get("rag", []))
    out = {"n": len(T), "canonical": is_c.mean(), "override": len(over) / max(is_c.sum(), 1),
           "override_pairs": collections.Counter(over).most_common(5),
           "distinct_directives": len(set(t["directive"].strip().lower() for t in T)),
           "rag": {k: v / sum(rag.values()) for k, v in rag.most_common()} if rag else {},
           "tokens": float(np.mean([t.get("llm_tokens", 0) for t in T]))}
    return out


def main():
    EN = A.DISPLAY_NAMES
    lines = []
    for d in sorted(p.name for p in (ROOT / "results" / "eval").iterdir()):
        s = stats(d)
        if not s:
            continue
        k = "".join(ch for ch in d if ch.isalpha())
        print(d, f"n={s['n']} canonical {100 * s['canonical']:.1f}% corrected {100 * s['override']:.1f}% "
                 f"distinct directives {s['distinct_directives']} tokens {s['tokens']:.0f}",
              [(EN[a], EN[b], c) for (a, b), c in s["override_pairs"]])
        lines += [rf"\expandafter\def\csname x@{k}@canon\endcsname{{{100 * s['canonical']:.1f}}}",
                  rf"\expandafter\def\csname x@{k}@override\endcsname{{{100 * s['override']:.1f}}}",
                  rf"\expandafter\def\csname x@{k}@distinct\endcsname{{{s['distinct_directives']:,}}}".replace(",", "\\,"),
                  rf"\expandafter\def\csname x@{k}@decisions\endcsname{{{s['n']:,}}}".replace(",", "\\,"),
                  rf"\expandafter\def\csname x@{k}@tokens\endcsname{{{s['tokens']:.0f}}}"]
        if s["rag"]:
            print("   documents:", {a: round(b, 3) for a, b in s["rag"].items()})
    lines.insert(0, r"\makeatletter\newcommand{\xs}[2]{\@ifundefined{x@#1@#2}{\textbf{??}}{\@nameuse{x@#1@#2}}}\makeatother")
    out = ROOT / "reports" / "tables" / "macros_extra.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("written", out)


if __name__ == "__main__":
    main()
