"""The simulator is deterministic: the baselines without learned parts reproduce
the published per-episode metrics exactly (results/eval/*/metrics.jsonl)."""
import json
import math
from pathlib import Path

import pytest

from lexomotion import actions as A
from lexomotion import episodes as EP
from lexomotion.baselines.nav2like import run_episode
from lexomotion.env import NavEnv

RESULTS = Path(__file__).resolve().parents[1] / "results" / "eval"


def published(tag):
    return {(m["scenario"], m["k"]): m for m in map(json.loads, open(RESULTS / tag / "metrics.jsonl"))}


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], float):
            assert math.isclose(a[k], b[k], rel_tol=1e-9, abs_tol=1e-12), k
        else:
            assert a[k] == b[k], k


def run(tag, d):
    safety = tag != "nav2_nosafety"
    env = NavEnv(EP.build_spec(d), seed=d["ep_seed"], safety=safety)
    if tag.startswith("nav2"):
        m = run_episode(env)
    else:
        while not env.done:
            env.macro_step(a=A.FOLLOW_ROUTE)
        m = env.metrics()
    m.update({k: d[k] for k in ("scenario", "split", "k", "map_seed", "ep_seed")})
    m["method"] = tag
    return m


@pytest.mark.parametrize("tag", ["route_only", "nav2_nosafety", "nav2_safety"])
@pytest.mark.parametrize("scenario", EP.FAMILIES)
def test_first_episodes(tag, scenario):
    ref = published(tag)
    for d in EP.episode_list(scenario, "test", 2):
        same(run(tag, d), ref[(scenario, d["k"])])
