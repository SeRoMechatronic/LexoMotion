"""Act stage: the catalogue of ten executable manoeuvres (primitives).

* Velocities stay within the measured limits of the robot (Nav2: 0.26 m/s and
  1 rad/s; lateral motion of the mecanum base: 0.20 m/s).
* Every primitive is a MACRO-ACTION of ``T_A`` seconds that the fast layer runs
  at 20 Hz behind the safety filter: an LLM deciding at about 1 Hz cannot
  command velocities directly.
* Two primitives are closed loop: FACE-GOAL and FOLLOW-ROUTE (A* route on the
  on-board memory). Without them, open-loop primitives cannot meet the 0.15 m
  goal tolerance.

.. note::
   The internal identifiers (``NAMES``) are kept exactly as they were when the
   released models were trained: they appear in the prompt ("Last actions:
   ..."), so renaming them would change the inputs of the fine-tuned language
   model. Use :data:`DISPLAY_NAMES` for the names used in the paper.
"""
from __future__ import annotations

import math

import numpy as np

from .mapping import lookahead
from .robot import ROBOT

T_A = 1.0          # s per macro-action

ACTIONS = [
    # identifier,                      vx,    vy,    wz,  description used in the prompts
    ("AVANCE_LINEAL_RAPIDO",           0.26,  0.0,   0.0, "drive straight forward fast (0.26 m/s)"),
    ("AVANCE_LINEAL_CAUTO",            0.12,  0.0,   0.0, "drive straight forward slowly (0.12 m/s)"),
    ("GIRO_PROGRESIVO_IZQUIERDA",      0.12,  0.0,   0.5, "arc forward while turning left"),
    ("GIRO_PROGRESIVO_DERECHA",        0.12,  0.0,  -0.5, "arc forward while turning right"),
    ("DESPLAZAMIENTO_LATERAL_IZQ",     0.0,   0.20,  0.0, "strafe sideways to the left (mecanum)"),
    ("DESPLAZAMIENTO_LATERAL_DER",     0.0,  -0.20,  0.0, "strafe sideways to the right (mecanum)"),
    ("PARADA",                         0.0,   0.0,   0.0, "stop and wait in place"),
    ("RETROCESO_DESATASCO",           -0.12,  0.0,   0.3, "back up while turning to get unstuck"),
    ("ORIENTAR_A_META",                None,  None,  None, "rotate in place to face the goal"),
    ("SEGUIR_RUTA",                    None,  None,  None, "follow the planned route on the robot's own map"),
]
NAMES = [a[0] for a in ACTIONS]
M = len(ACTIONS)
IDX = {n: i for i, n in enumerate(NAMES)}

#: Names of the primitives in the paper, in the same order as :data:`ACTIONS`.
DISPLAY_NAMES = ["fast-forward", "cautious-forward", "arc-left", "arc-right", "strafe-left", "strafe-right",
                 "stop", "back-up-turn", "face-goal", "follow-route"]
DISPLAY = dict(zip(NAMES, DISPLAY_NAMES))
FOLLOW_ROUTE = IDX["SEGUIR_RUTA"]
FACE_GOAL = IDX["ORIENTAR_A_META"]


def primitive_cmd(a: int, pose, goal, path):
    """Body-frame velocity (vx, vy, wz) requested by primitive ``a`` in this cycle."""
    name, vx, vy, wz, _ = ACTIONS[a]
    if vx is not None:
        return np.array([vx, vy, wz], float)
    x, y, yaw = pose
    if name == "ORIENTAR_A_META":
        th = (math.atan2(goal[1] - y, goal[0] - x) - yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(th) < 0.08:
            return np.zeros(3)
        return np.array([0.0, 0.0, float(np.clip(2.0 * th, -0.8, 0.8))])
    # FOLLOW-ROUTE: holonomic pure pursuit 0.6 m ahead along the route
    tgt = lookahead(path, (x, y), 0.6) if path is not None else None
    if tgt is None:
        tgt = np.asarray(goal)
    dx, dy = tgt[0] - x, tgt[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    d = math.hypot(lx, ly)
    th = math.atan2(ly, lx)
    dist_goal = math.hypot(goal[0] - x, goal[1] - y)
    v = min(0.22, 0.6 * dist_goal + 0.04)
    if abs(th) > 1.2:                       # far to the side or behind: turn first
        return np.array([0.0, 0.0, float(np.clip(2.0 * th, -0.8, 0.8))])
    vx_ = v * lx / max(d, 1e-6)
    vy_ = float(np.clip(v * ly / max(d, 1e-6), -ROBOT.vy_max, ROBOT.vy_max))
    return np.array([vx_, vy_, float(np.clip(1.5 * th, -0.8, 0.8))])
