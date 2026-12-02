"""Deterministic episode sets. Training and test use disjoint map and episode
seeds (the procedural test maps are never seen during training). In the twins
of the real rooms only the start, the goal and the pedestrians change."""
from __future__ import annotations

from functools import lru_cache

from . import maps, sim2d

FAMILIES = ["office", "culdesac", "warehouse", "twin"]


def episode_list(scenario, split, n, offset=0):
    base = {"train": 0, "test": 100000, "val": 50000}[split]
    out = []
    for k in range(offset, offset + n):
        out.append({"scenario": scenario, "split": split, "k": k,
                    "map_seed": base + 7 * k + 1, "ep_seed": base + 1000 + k})
    return out


@lru_cache(maxsize=64)
def _grid(scenario, map_seed):
    if scenario == "twin":
        return maps.twin(maps.TWINS[map_seed % 2])
    return maps.SCENARIOS[scenario](map_seed)


def build_spec(d, domain_rand=True):
    g = _grid(d["scenario"], d["map_seed"])
    cfg = dict(sim2d.SCENARIO_CFG[d["scenario"]])
    return sim2d.make_episode(g, d["ep_seed"], d["scenario"], domain_rand=domain_rand, **cfg)
