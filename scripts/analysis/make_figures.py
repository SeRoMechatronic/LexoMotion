#!/usr/bin/env python3
"""The data figures of the paper, all computed from results/ and runs/ -> reports/figures/ (PDF + PNG).

    python scripts/analysis/make_figures.py [scenarios|results|loop|safety|latency|actions|prompt|qualitative|isaac|all]

The figures that show decisions or trajectories need the raw results
(python scripts/download.py --groups results); the learning-loop figure needs the loop data.
"""
import glob
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
EVAL = ROOT / "results" / "eval"

# validated categorical palette (fixed order, never cycled)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42})
SCEN = ["office", "culdesac", "warehouse", "twin"]
SCEN_TXT = {"office": "S1 Office", "culdesac": "S2 Cul-de-sac", "warehouse": "S3 Warehouse", "twin": "S4 Real-room twins"}

# methods of the paper: folder -> (label, colour); the colour follows the method in every figure
METHODS = json.load(open(ROOT / "results" / "methods.json")) if (ROOT / "results" / "methods.json").exists() else {}


def load(name):
    f = EVAL / name / "metrics.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot(x, B=4000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = np.random.default_rng(seed).choice(x, (B, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("figure", name)


# ------------------------------------------------------------------ scenarios
def fig_scenarios(method_dir=None):
    from lexomotion import episodes as EP
    method_dir = method_dir or METHODS.get("_traj_method", "nav2_nosafety")
    picks = [("office", 3), ("culdesac", 5), ("warehouse", 7), ("twin", 0), ("twin", 1)]
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.45), gridspec_kw={"width_ratios": [1.45, 1.17, 1.38, 0.42, 1.0]})
    for ax, (sc, k) in zip(axs, picks):
        d = EP.episode_list(sc, "test", 1, offset=k)[0]
        spec = EP.build_spec(d)
        g = spec.grid
        occ = g.occ.astype(float)
        ax.imshow(1 - 0.85 * occ, origin="lower", extent=g.extent(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for p in spec.peds:
            ax.plot(p.path[:, 0], p.path[:, 1], "-", color=PAL[0], lw=0.6, alpha=0.7)
        f = EVAL / method_dir / "traj" / f"{sc}_{k:04d}.npz"
        if f.exists():
            t = np.load(f)["traj"]
            ax.plot(t[:, 0], t[:, 1], "-", color=PAL[1], lw=1.2)
        ax.plot(*spec.start[:2], "o", ms=5, mfc="white", mec=INK, mew=1.0)
        ax.plot(*spec.goal, "*", ms=9, mfc=PAL[3], mec=INK, mew=0.6)
        if sc == "twin":
            free = np.argwhere(g.occ == 0)
            (i0, j0), (i1, j1) = free.min(0), free.max(0)
            x0, x1 = g.x0 + j0 * g.res - 0.5, g.x0 + (j1 + 1) * g.res + 0.5
            y0, y1 = g.y0 + i0 * g.res - 0.5, g.y0 + (i1 + 1) * g.res + 0.5
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        title = SCEN_TXT[sc] if sc != "twin" else ("S4 dining-hall twin" if "dining" in g.name else "S4 laboratory twin")
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, "scenarios")


# ------------------------------------------------------------------ main results
def fig_results(order=None, name="results_main"):
    order = order or METHODS.get("_main_order", [])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    n = len(order)
    w = 0.8 / n
    for mi, m in enumerate(order):
        lab, col = METHODS[m]["label"], PAL[METHODS[m]["color"]]
        ms = load(m)
        for si, sc in enumerate(SCEN):
            x = [r for r in ms if r["scenario"] == sc]
            if not x:
                continue
            k, N = sum(r["success"] for r in x), len(x)
            sr, (lo, hi) = k / N, wilson(k, N)
            spl, slo, shi = boot([r["spl"] for r in x])
            xpos = si + (mi - (n - 1) / 2) * w
            axs[0].bar(xpos, 100 * sr, w * 0.9, color=col, label=lab if si == 0 else None, edgecolor="white", linewidth=0.5)
            axs[0].errorbar(xpos, 100 * sr, yerr=[[max(0, 100 * (sr - lo))], [max(0, 100 * (hi - sr))]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2)
            axs[1].bar(xpos, spl, w * 0.9, color=col, edgecolor="white", linewidth=0.5)
            axs[1].errorbar(xpos, spl, yerr=[[max(0, spl - slo)], [max(0, shi - spl)]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2)
    for ax, yl in zip(axs, ["Success rate (%)", "SPL"]):
        ax.set_xticks(range(len(SCEN))); ax.set_xticklabels([SCEN_TXT[s].replace(" ", "\n", 1) for s in SCEN], fontsize=7)
        ax.set_ylabel(yl); ax.grid(axis="x", visible=False)
    axs[0].set_ylim(0, 105); axs[1].set_ylim(0, 1.05)
    fig.legend(loc="upper center", ncol=min(n, 4), fontsize=7, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save(fig, name)


# ------------------------------------------------------------------ learning loop
def fig_loop():
    stages = METHODS.get("_loop_stages", [])
    if not stages:
        return
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    xs = np.arange(len(stages))
    for si, sc in enumerate(SCEN + ["all"]):
        srs, spls, lo, hi = [], [], [], []
        for st in stages:
            x = [r for r in load(st["dir"]) if sc == "all" or r["scenario"] == sc]
            if not x:
                srs.append(np.nan); spls.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
            k, N = sum(r["success"] for r in x), len(x)
            a, b = wilson(k, N)
            srs.append(100 * k / N); lo.append(100 * a); hi.append(100 * b)
            spls.append(np.mean([r["spl"] for r in x]))
        col = INK if sc == "all" else PAL[si]
        lw = 2.0 if sc == "all" else 1.2
        lab = "All" if sc == "all" else SCEN_TXT[sc]
        axs[0].plot(xs, srs, "-o", color=col, lw=lw, ms=3.5, label=lab)
        if sc == "all":
            axs[0].fill_between(xs, lo, hi, color=INK, alpha=0.08, lw=0)
        axs[1].plot(xs, spls, "-o", color=col, lw=lw, ms=3.5)
    # mean return of the training (collection) episodes per round
    rets = []
    for r in range(1, 10):
        f = ROOT / "runs" / "loop" / f"r{r}" / "collect" / "metrics.jsonl"
        if f.exists():
            rets.append(boot([json.loads(l)["return"] for l in open(f)]))
    if rets:
        m, a, b = zip(*rets)
        rx = np.arange(1, len(rets) + 1)
        axs[2].plot(rx, m, "-o", color=PAL[0], lw=1.5, ms=3.5)
        axs[2].fill_between(rx, a, b, color=PAL[0], alpha=0.15, lw=0)
        axs[2].set_xticks(rx); axs[2].set_xlabel("Collection round"); axs[2].set_ylabel("Training return (exploration)")
    for ax, yl in zip(axs[:2], ["Test success rate (%)", "Test SPL"]):
        ax.set_xticks(xs); ax.set_xticklabels([s["label"] for s in stages], rotation=25, ha="right", fontsize=6.5); ax.set_ylabel(yl)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "learning_loop")


# ------------------------------------------------------------------ safety and latency
def fig_safety(order=None):
    order = order or METHODS.get("_main_order", [])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for mi, m in enumerate(order):
        x = load(m)
        if not x:
            continue
        col = PAL[METHODS[m]["color"]]
        c, cl, ch = boot([r["violations_per_m"] for r in x])
        k, N = sum(r["collision"] for r in x), len(x)
        a, b = wilson(k, N)
        axs[0].barh(mi, 100 * k / N, color=col, height=0.7)
        axs[0].errorbar(100 * k / N, mi, xerr=[[max(0, 100 * (k / N - a))], [max(0, 100 * (b - k / N))]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
        axs[1].barh(mi, c, color=col, height=0.7)
        axs[1].errorbar(c, mi, xerr=[[max(0, c - cl)], [max(0, ch - c)]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
    for ax, xl in zip(axs, ["Collision rate (%)", "$C_r$ (collisions + safety-zone entries per m)"]):
        ax.set_yticks(range(len(order))); ax.set_yticklabels([METHODS[m]["label"] for m in order], fontsize=7)
        ax.invert_yaxis(); ax.set_xlabel(xl); ax.grid(axis="y", visible=False)
    axs[1].set_yticklabels([])
    fig.tight_layout()
    save(fig, "safety")


def fig_latency(order=None):
    """Latency per decision (results/latency.json, scripts/latency_bench.py)."""
    L = json.load(open(ROOT / "results" / "latency.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.2), gridspec_kw={"width_ratios": [1.1, 1]})
    one = [l for l in L["llm"] if l["conc"] == 1][0]
    mods = [("RAG (GPU)", L["rag_ms_cuda"], PAL[2]), ("Classifier (GPU)", L["cls_ms_cuda"], PAL[6]),
            ("RAG (CPU)", L["rag_ms_cpu"], PAL[2]), ("Classifier (CPU)", L["cls_ms_cpu"], PAL[6]),
            ("Reasoner (1 robot)", one["mean_ms"], PAL[1])]
    for i, (lab, v, c) in enumerate(mods):
        axs[0].barh(i, v, color=c, height=0.6, alpha=1.0 if "CPU" not in lab else 0.55)
        axs[0].text(v * 1.15, i, f"{v:.1f} ms" if v < 100 else f"{v:.0f} ms", va="center", fontsize=6.5, color=INK2)
    axs[0].set_xscale("log"); axs[0].set_xlim(0.5, 2e4)
    axs[0].set_yticks(range(len(mods))); axs[0].set_yticklabels([m[0] for m in mods], fontsize=7); axs[0].invert_yaxis()
    axs[0].set_xlabel("Mean latency per decision (ms, log scale)"); axs[0].grid(axis="y", visible=False)
    cs = [l["conc"] for l in L["llm"]]
    axs[1].plot(cs, [l["mean_ms"] / 1e3 for l in L["llm"]], "-o", color=PAL[1], lw=1.5, ms=4, label="mean latency")
    axs[1].plot(cs, [l["p95_ms"] / 1e3 for l in L["llm"]], "--o", color=PAL[1], lw=1.0, ms=3, label="95th percentile")
    for l in L["llm"]:
        axs[1].text(l["conc"], l["p95_ms"] / 1e3 + 0.25, f"{l['throughput_dec_s']:.1f} dec/s", ha="center", fontsize=6, color=INK2)
    axs[1].set_xscale("log", base=2); axs[1].set_xticks(cs); axs[1].set_xticklabels([str(c) for c in cs])
    axs[1].set_xlabel("Concurrent robots sharing the GPU"); axs[1].set_ylabel("Reasoner latency (s)")
    axs[1].set_ylim(0, max(l["p95_ms"] for l in L["llm"]) / 1e3 * 1.35); axs[1].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "latency")


# ------------------------------------------------------------------ chosen primitives
def fig_actions(dirs=None):
    from lexomotion import actions as A
    dirs = dirs or METHODS.get("_action_dirs", [])
    EN = A.DISPLAY_NAMES
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    rows = []
    for d in dirs:
        T = [json.loads(l) for f in glob.glob(str(EVAL / d["dir"] / "tuples_*.jsonl")) for l in open(f)]
        cnt = np.bincount([t["action"] for t in T if t.get("action") is not None], minlength=A.M)
        rows.append((d["label"], cnt / max(cnt.sum(), 1)))
    cols = PAL + ["#8a8984", "#c3c2b7"]
    for ri, (lab, frac) in enumerate(rows):
        left = 0
        for a in range(A.M):
            ax.barh(ri, frac[a], left=left, color=cols[a], height=0.62, edgecolor="white", linewidth=0.8,
                    label=EN[a] if ri == 0 else None)
            if frac[a] > 0.07:
                ax.text(left + frac[a] / 2, ri, f"{100 * frac[a]:.0f}%", ha="center", va="center", fontsize=6, color="white")
            left += frac[a]
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("Fraction of decisions"); ax.grid(False)
    ax.legend(ncol=5, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.42))
    fig.tight_layout()
    save(fig, "actions")


# ------------------------------------------------------------------ prompt example
def fig_prompt(tuple_file=None, idx=None):
    """A REAL decision of the final system: with a proximity alarm and a
    manoeuvre other than following the route (the most informative ones)."""
    from lexomotion import actions as A
    cfg = METHODS.get("_prompt_example", {})
    EN = A.DISPLAY_NAMES
    T = [json.loads(l) for f in sorted(glob.glob(str(EVAL / cfg.get("dir", "lexomotion_final") / "tuples_*.jsonl"))) for l in open(f)]
    T = [t for t in T if "prompt" in t and t.get("reasoning") and "alarms (<0.30 m from the chassis): none" not in t["prompt"]
         and t["action"] not in (A.FOLLOW_ROUTE,) and 0 < t["reward"] < 50 and t.get("outcome") == "success"]
    if not T:
        return
    T.sort(key=lambda t: (t["scenario"] != cfg.get("scenario", "warehouse"), -t["reward"]))
    t = T[cfg.get("index", 0)]
    prompt = t["prompt"].replace("\nRespond with the JSON object only.", "")
    for es, en in zip(A.NAMES, EN):                  # internal identifiers shown with the names of the paper
        prompt = prompt.replace(es, en)
    def wrap(s_, w=122):
        return [ln for line in s_.split("\n") for ln in (textwrap.wrap(line, w) or [""])]
    resp = json.loads(t["response"])
    blocks = [("PROMPT (user part, rebuilt at every decision; the system part fixes the role and the manoeuvres)", wrap(prompt), PAL[0]),
              ("ANSWER OF THE LLM (JSON that follows the schema)", wrap("reasoning: " + resp.get("reasoning", "")) + wrap("directive: " + resp.get("directive", "")), PAL[1])]
    p_ = np.array(t["probs"]); top = np.argsort(-p_)[:3]
    blocks.append(("BERT CLASSIFIER", ["   ".join(f"P({EN[a]}) = {p_[a]:.2f}" for a in top) + f"   ->  executed: {EN[t['action']]}   (reward {t['reward']:+.2f})"], PAL[6]))
    n = sum(len(b[1]) + 2 for b in blocks)
    lh = 0.118
    fig = plt.figure(figsize=(7.2, lh * n + 0.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, n)
    y = n - 0.6
    for title, lines, col in blocks:
        ax.text(0.01, y, title, fontsize=6.6, weight="bold", color=col, va="top"); y -= 1.2
        for ln in lines:
            ax.text(0.01, y, ln, fontsize=5.6, family="DejaVu Sans Mono", color=INK, va="top"); y -= 1.0
        y -= 0.6
    save(fig, "prompt_example")
    json.dump({"scenario": t["scenario"], "k": t["k"], "step": t["step"]}, open(OUT / "prompt_example_source.json", "w"))


# ------------------------------------------------------------------ qualitative episode
def fig_qualitative(method_dir="lexomotion_final", picks=None):
    from lexomotion import actions as A, episodes as EP
    EN = A.DISPLAY_NAMES
    T = [json.loads(l) for f in sorted(glob.glob(str(EVAL / method_dir / "tuples_*.jsonl"))) for l in open(f)]
    ms = {(m["scenario"], m["k"]): m for m in load(method_dir)}
    if not T:
        return
    # by default: a successful episode of S3 (pedestrians) and one of S1, with several different primitives
    by = {}
    for t in T:
        by.setdefault((t["scenario"], t["k"]), []).append(t)
    def score(key):
        ep = by[key]; m = ms.get(key, {})
        return (m.get("success", 0), len(set(t["action"] for t in ep)), -len(ep))
    picks = picks or [max([k for k in by if k[0] == sc], key=score) for sc in ("warehouse", "office")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, key in zip(axs, picks):
        sc, k = key
        d = EP.episode_list(sc, "test", 1, offset=k)[0]
        spec = EP.build_spec(d); g = spec.grid
        ax.imshow(1 - 0.85 * g.occ, origin="lower", extent=g.extent(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for p_ in spec.peds:
            ax.plot(p_.path[:, 0], p_.path[:, 1], "-", color=PAL[0], lw=0.6, alpha=0.6)
        tr = np.load(EVAL / method_dir / "traj" / f"{sc}_{k:04d}.npz")["traj"]
        ax.plot(tr[:, 0], tr[:, 1], "-", color=PAL[1], lw=1.3)
        ax.plot(*spec.start[:2], "o", ms=5, mfc="white", mec=INK); ax.plot(*spec.goal, "*", ms=10, mfc=PAL[3], mec=INK, mew=0.6)
        ep = sorted(by[key], key=lambda t: t["step"])
        # decisions where the primitive changes (at most 4), with their directive
        chg = [i for i in range(1, len(ep)) if ep[i]["action"] != ep[i - 1]["action"]]
        sel = [chg[int(j)] for j in np.linspace(0, len(chg) - 1, min(4, len(chg)))] if chg else []
        for n, i in enumerate(sel, 1):
            idx = min(int(round(ep[i]["t"] / 0.05)), len(tr) - 1)
            x, y = tr[idx, 0], tr[idx, 1]
            ax.plot(x, y, "o", ms=7, mfc=PAL[6], mec="white", mew=0.8)
            ax.text(x, y, str(n), ha="center", va="center", fontsize=5.5, color="white", weight="bold")
            txt = textwrap.fill(f"{n}. \"{ep[i]['directive']}\" -> {EN[ep[i]['action']]}", 62)
            ax.text(0.0, -0.06 - 0.105 * (n - 1), txt, transform=ax.transAxes, fontsize=5.4, va="top", color=INK)
        m = ms.get(key, {})
        ax.set_title(f"{SCEN_TXT[sc]}: {m.get('outcome', '?')}, SPL {m.get('spl', 0):.2f}, {m.get('decisions', 0)} decisions", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s_ in ax.spines.values():
            s_.set_visible(False)
    fig.subplots_adjust(bottom=0.36, wspace=0.08, left=0.01, right=0.99, top=0.93)
    save(fig, "qualitative")


# ------------------------------------------------------------------ Isaac
def fig_isaac():
    from lexomotion import maps
    R = ROOT / "results" / "isaac"
    rooms = [("lab", "lab_twin", "Laboratory twin"), ("dining", "dining_hall_twin", "Dining-hall twin")]
    meth = [("nav2", "Nav2-like", PAL[1]), ("lexomotion", "LexoMotion (ours)", PAL[0])]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, (room, mapn, title) in zip(axs, rooms):
        g = maps.twin(mapn)
        ax.imshow(1 - 0.85 * g.occ, origin="lower", extent=g.extent(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        lims = []
        for m, lab, col in meth:
            for i, f in enumerate(sorted((R / f"{room}_{m}").glob("traj_*.npz"))[:6]):
                d = np.load(f); t = d["traj"]
                ax.plot(t[:, 0], t[:, 1], "-", color=col, lw=1.0, alpha=0.85, label=lab if i == 0 else None)
                ax.plot(*d["goal"], "*", ms=7, mfc=PAL[3], mec=INK, mew=0.4)
                lims.append(t[:, :2])
        if lims:
            P_ = np.concatenate(lims); pad = 1.0
            ax.set_xlim(P_[:, 0].min() - pad, P_[:, 0].max() + pad); ax.set_ylim(P_[:, 1].min() - pad, P_[:, 1].max() + pad)
        ax.set_title(title, fontsize=7.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_aspect("equal")
    axs[1].legend(fontsize=6.5, loc="lower right", frameon=True, framealpha=0.95, edgecolor=INK2)
    fig.tight_layout()
    save(fig, "isaac_traj")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"scenarios": fig_scenarios, "results": fig_results, "loop": fig_loop, "safety": fig_safety,
           "latency": fig_latency, "actions": fig_actions, "prompt": fig_prompt, "qualitative": fig_qualitative, "isaac": fig_isaac}
    for k, f in fns.items():
        if what in ("all", k):
            f()
