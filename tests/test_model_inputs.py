"""The released classifier and LoRA adapters were trained on a fixed text interface.

``tests/data/golden_inputs.json`` was produced with the exact code that ran the
experiments of the paper. These tests rebuild the same states and check that the
prompt, the state text, the document-search query and the state vector are
unchanged, character by character.
"""
import json
from pathlib import Path

import pytest

from lexomotion import actions as A
from lexomotion import episodes as EP
from lexomotion import prompt as P
from lexomotion import state as S
from lexomotion.env import NavEnv
from lexomotion.rag import RAG

GOLDEN = json.loads((Path(__file__).parent / "data" / "golden_inputs.json").read_text())
CHUNKS = [("Keep a margin of 0.3 m from walls.", "01_jetauto_pro_manual.md", 0.9),
          ("Strafe through narrow doors.", "02_narrow_passages_holonomic.md", 0.8)]
SEQ = ["SEGUIR_RUTA", "ORIENTAR_A_META", "AVANCE_LINEAL_CAUTO", "GIRO_PROGRESIVO_IZQUIERDA",
       "SEGUIR_RUTA", "PARADA", "SEGUIR_RUTA", "DESPLAZAMIENTO_LATERAL_DER"]


def test_fixed_texts():
    assert P.SYSTEM == GOLDEN["system"]
    assert P.SYSTEM_VLA == GOLDEN["system_vla"]
    assert P.SCHEMA == GOLDEN["schema"]
    assert P.SCHEMA_VLA == GOLDEN["schema_vla"]
    assert list(A.NAMES) == GOLDEN["action_names"]


@pytest.mark.parametrize("scenario", EP.FAMILIES)
def test_inputs_along_episodes(scenario):
    cases = [c for c in GOLDEN["cases"] if c["scenario"] == scenario]
    assert cases
    got = []
    for k in sorted({c["k"] for c in cases}):
        d = EP.episode_list(scenario, "test", 1, offset=k)[0]
        env = NavEnv(EP.build_spec(d), seed=d["ep_seed"], safety=True)
        for i, name in enumerate(SEQ):
            if env.done:
                break
            o = env.observe()
            got.append({"scenario": scenario, "k": k, "step": i,
                        "messages": P.build_messages(o, CHUNKS),
                        "messages_vla": P.build_messages(o, None, vla=True),
                        "messages_hint": P.build_messages(o, CHUNKS[:1], hint="strafe sideways right"),
                        "text_compact": S.to_text(o, compact=True),
                        "rag_query": RAG.query_from_obs(o),
                        "x": [float(v) for v in o.vector()]})
            env.macro_step(a=A.IDX[name])
    assert len(got) == len(cases)
    for g, c in zip(got, cases):
        assert g == c, f"{scenario} k={c['k']} step={c['step']}"
