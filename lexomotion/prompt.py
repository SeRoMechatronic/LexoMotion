"""Think stage: dynamic prompt. The prompt is rebuilt at every decision from the
state x_t (as text), the recent actions and the passages retrieved by the
document search, and asks the model to reason BEFORE giving its directive. The
output format is enforced with a JSON schema (guided decoding).

.. warning::
   ``SYSTEM`` and :func:`build_messages` define the exact prompt that the
   released LoRA adapters were trained on. Changing them changes the inputs of
   the fine-tuned model.
"""
from __future__ import annotations

from .state import to_text

SYSTEM = """You are the reasoning module of an autonomous mobile robot (a small four-wheel mecanum base, 0.30 x 0.26 m) that must reach a goal without colliding, along a short path. You do not control the motors directly: you think about the situation and then issue ONE tactical directive in plain English, which an executor translates into one of the robot's manoeuvres and runs for one second under a safety filter.

Manoeuvres the executor can run: drive forward fast; drive forward slowly; arc forward turning left; arc forward turning right; strafe sideways left; strafe sideways right; stop and wait; back up while turning; rotate in place to face the goal; follow the planned route on the robot's own map.

Think before you act: in "reasoning", analyse the free space, the goal direction, the route planner, the alarms and the recent progress in at most 60 words. Then give in "directive" a single short imperative sentence describing the one manoeuvre to perform now."""

SYSTEM_VLA = """You are the controller of an autonomous mobile robot (a small four-wheel mecanum base, 0.30 x 0.26 m) that must reach a goal without colliding, along a short path. You command the velocities of the base directly for the next second: forward speed vx in [-0.26, 0.26] m/s, lateral speed vy in [-0.20, 0.20] m/s (positive = left), and turn rate wz in [-1.0, 1.0] rad/s (positive = counter-clockwise, to the left).

Think before you act: in "reasoning", analyse the free space, the goal direction, the route planner, the alarms and the recent progress in at most 60 words. Then give the three velocities as numbers."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": 450},
        "directive": {"type": "string", "maxLength": 160},
    },
    "required": ["reasoning", "directive"],
    "additionalProperties": False,
}

SCHEMA_VLA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": 450},
        "vx": {"type": "number", "minimum": -0.26, "maximum": 0.26},
        "vy": {"type": "number", "minimum": -0.20, "maximum": 0.20},
        "wz": {"type": "number", "minimum": -1.0, "maximum": 1.0},
    },
    "required": ["reasoning", "vx", "vy", "wz"],
    "additionalProperties": False,
}


def build_messages(obs, rag_chunks=None, vla=False, hint=None):
    parts = ["Current telemetry:", to_text(obs)]
    if rag_chunks:
        parts.append("\nRelevant operating knowledge (retrieved):")
        for i, (txt, src, _) in enumerate(rag_chunks, 1):
            parts.append(f"[{i}] ({src}) {txt.strip()}")
    if hint is not None:            # only for the STaR rationalisation
        parts.append(f"\nHint (from hindsight): the best manoeuvre here turned out to be: {hint}. "
                     "Explain why, as if you had found it yourself, without mentioning the hint.")
    parts.append("\nRespond with the JSON object only.")
    return [{"role": "system", "content": SYSTEM_VLA if vla else SYSTEM},
            {"role": "user", "content": "\n".join(parts)}]
