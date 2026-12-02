"""The LexoMotion agent: dynamic prompt -> document search -> LLM (reasons and
gives a directive) -> BERT classifier (primitive) -> fast layer behind the
safety filter. The ablation variants are selected by configuration:

    full    document search + LLM + classifier (+ whatever the loop learned)
    norag   without document search                       (ablation A)
    nollm   without LLM: the classifier only sees the state (ablation B)
    vla     without classifier: the LLM outputs velocities (ablation C = baseline B3)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import actions as A
from .prompt import build_messages
from .rag import RAG
from .state import to_text


@dataclass
class AgentCfg:
    variant: str = "full"            # full | norag | nollm | vla
    explore_eps: float = 0.0         # epsilon-greedy exploration of the classifier (data collection)
    sample_cls: bool = False         # sample from the softmax instead of the argmax
    llm_temperature: float = 0.7


class LexoMotionAgent:
    def __init__(self, cfg: AgentCfg, reasoner=None, classifier=None, rag: RAG | None = None, rng=None):
        self.cfg, self.llm, self.cls, self.rag = cfg, reasoner, classifier, rag
        self.rng = rng or np.random.default_rng(0)

    async def decide(self, env):
        """One decision. Returns (primitive index or None, velocity or None, record)."""
        cfg = self.cfg
        o = env.observe()
        rec = {"t": round(o.t, 2), "x": o.vector().round(4).tolist(), "state_text": to_text(o, compact=True)}
        lat = {}
        chunks = None
        if cfg.variant in ("full", "vla") and self.rag is not None:
            chunks = self.rag.query(self.rag.query_from_obs(o))
            lat["rag_ms"] = self.rag.last_ms
            rec["rag"] = [c[1] for c in chunks]
        if cfg.variant == "nollm":
            directive, resp = "", ""
        else:
            msgs = build_messages(o, chunks, vla=(cfg.variant == "vla"))
            outs, usage = await self.llm.generate(msgs, vla=(cfg.variant == "vla"), temperature=cfg.llm_temperature)
            resp, d = outs[0]
            lat["llm_ms"] = usage["ms"]; rec["llm_tokens"] = usage["completion_tokens"]; rec["prompt_tokens"] = usage["prompt_tokens"]
            rec["prompt"] = msgs[1]["content"]
            rec["response"] = resp
            if cfg.variant == "vla":
                try:
                    cmd = np.array([float(d["vx"]), float(d["vy"]), float(d["wz"])])
                except (KeyError, TypeError, ValueError):
                    cmd = np.zeros(3); rec["parse_error"] = True
                rec["cmd"] = cmd.round(3).tolist(); rec["lat"] = lat
                return None, cmd, rec
            directive = str(d.get("directive", "stop and wait"))
            rec["reasoning"] = str(d.get("reasoning", ""))
        rec["directive"] = directive
        t = time.perf_counter()
        p = self.cls.proba([directive], [rec["state_text"]])[0]
        lat["cls_ms"] = (time.perf_counter() - t) * 1e3
        if cfg.sample_cls:
            a = int(self.rng.choice(A.M, p=p))
        else:
            a = int(np.argmax(p))
        if cfg.explore_eps > 0 and self.rng.random() < cfg.explore_eps:
            a = int(self.rng.integers(A.M))
            rec["explored"] = True
        rec["action"] = a
        rec["p_action"] = float(p[a])
        rec["probs"] = p.round(4).tolist()
        rec["lat"] = lat
        return a, None, rec


async def run_episode(agent, env, record=True, on_decision=None):
    recs = []
    while not env.done:
        if on_decision is not None:
            on_decision(env, len(recs))
        a, cmd, rec = await agent.decide(env)
        r, done, info = env.macro_step(a=a, cmd=cmd)
        rec["reward"] = r
        rec["intervened_total"] = env.safety.interventions
        if record:
            recs.append(rec)
    return env.metrics(), recs
