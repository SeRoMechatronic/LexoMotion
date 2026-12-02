import numpy as np

from lexomotion import actions as A
from lexomotion import episodes as EP
from lexomotion import maps
from lexomotion.env import NavEnv
from lexomotion.safety import SafetyFilter
from lexomotion.state import DIM


def test_action_set():
    assert A.M == len(A.NAMES) == len(A.DISPLAY_NAMES) == 10
    assert A.DISPLAY[A.NAMES[A.FOLLOW_ROUTE]] == "follow-route"
    assert A.DISPLAY[A.NAMES[A.FACE_GOAL]] == "face-goal"


def test_splits_are_disjoint():
    seeds = {s: {(d["map_seed"], d["ep_seed"]) for f in EP.FAMILIES for d in EP.episode_list(f, s, 200)}
             for s in ("train", "val", "test")}
    assert not seeds["train"] & seeds["test"]
    assert not seeds["train"] & seeds["val"]
    assert not seeds["val"] & seeds["test"]


def test_twin_maps_load():
    for name in maps.TWINS:
        g = maps.twin(name)
        assert (g.occ == 1).any() and (g.occ == 0).any()


def test_state_vector():
    d = EP.episode_list("office", "test", 1)[0]
    env = NavEnv(EP.build_spec(d), seed=d["ep_seed"])
    x = env.observe().vector()
    assert x.shape == (DIM,) and np.isfinite(x).all()


def test_episode_is_deterministic():
    d = EP.episode_list("warehouse", "test", 1)[0]
    runs = []
    for _ in range(2):
        env = NavEnv(EP.build_spec(d), seed=d["ep_seed"])
        while not env.done:
            env.macro_step(a=A.FOLLOW_ROUTE)
        runs.append((env.metrics(), np.array(env.traj)))
    assert runs[0][0] == runs[1][0]
    assert np.array_equal(runs[0][1], runs[1][1])


def test_safety_filter():
    f = SafetyFilter()
    wall = np.array([[0.30, y] for y in np.linspace(-0.5, 0.5, 41)])      # a wall 0.15 m ahead of the chassis
    safe, hit = f((0.26, 0.0, 0.0), wall)
    assert hit and safe[0] < 0.26
    assert not f((0.0, 0.0, 0.0), wall)[1]                                 # stopping is always allowed
    assert not f((0.26, 0.0, 0.0), np.zeros((0, 2)))[1]                    # free space
    off = SafetyFilter(enabled=False)
    assert not off((0.26, 0.0, 0.0), wall)[1]
