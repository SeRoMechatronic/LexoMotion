"""Occupancy maps: the procedural benchmark scenarios (seeded) and the twins of
the two real rooms (maps built from the G4 lidar of the virtual robot in Isaac
Sim, stored in ``scenarios/maps/``).

Convention: occ[i, j] = 1 occupied, 0 free; row i <-> y, column j <-> x;
cell (i, j) covers [x0 + j*res, x0 + (j+1)*res) x [y0 + i*res, ...).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .paths import MAPS

RES = 0.05


@dataclass
class Grid:
    occ: np.ndarray                 # uint8 (H, W)
    res: float = RES
    x0: float = 0.0
    y0: float = 0.0
    name: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.occ.shape

    def w2c(self, x, y):
        return (np.floor((np.asarray(y) - self.y0) / self.res).astype(int),
                np.floor((np.asarray(x) - self.x0) / self.res).astype(int))

    def c2w(self, i, j):
        return self.x0 + (np.asarray(j) + 0.5) * self.res, self.y0 + (np.asarray(i) + 0.5) * self.res

    def copy(self):
        return Grid(self.occ.copy(), self.res, self.x0, self.y0, self.name, dict(self.meta))

    def clearance(self) -> np.ndarray:
        """Distance (m) from every cell to the nearest obstacle."""
        return ndimage.distance_transform_edt(self.occ == 0) * self.res

    def extent(self):
        H, W = self.occ.shape
        return (self.x0, self.x0 + W * self.res, self.y0, self.y0 + H * self.res)


# ---------------------------------------------------------------- drawing
def _rect(occ, res, x0, y0, x1, y1, val=1):
    H, W = occ.shape
    j0, j1 = int(round(min(x0, x1) / res)), int(round(max(x0, x1) / res))
    i0, i1 = int(round(min(y0, y1) / res)), int(round(max(y0, y1) / res))
    j0, i0 = max(j0, 0), max(i0, 0)
    j1, i1 = min(max(j1, j0 + 1), W), min(max(i1, i0 + 1), H)
    occ[i0:i1, j0:j1] = val


def _wall(occ, res, xa, ya, xb, yb, t=0.10):
    """Axis-aligned straight wall of thickness t between (xa, ya) and (xb, yb)."""
    if abs(ya - yb) < 1e-6:
        _rect(occ, res, min(xa, xb), ya - t / 2, max(xa, xb), ya + t / 2)
    else:
        _rect(occ, res, xa - t / 2, min(ya, yb), xa + t / 2, max(ya, yb))


def _border(occ, res, W, H, t=0.15):
    _rect(occ, res, 0, 0, W, t); _rect(occ, res, 0, H - t, W, H)
    _rect(occ, res, 0, 0, t, H); _rect(occ, res, W - t, 0, W, H)


# ---------------------------------------------------------------- S1 office
def office(seed: int) -> Grid:
    """Structured office: a 1.5 m central corridor, offices on both sides with
    0.9 m doors, desks (1.4 x 0.7 m) and chairs (0.45 x 0.45 m)."""
    rng = np.random.default_rng(seed)
    W, H = 16.0, 11.0
    occ = np.zeros((int(H / RES), int(W / RES)), np.uint8)
    _border(occ, RES, W, H)
    cy0, cy1 = 4.75, 6.25                                   # 1.5 m corridor
    _wall(occ, RES, 0, cy0, W, cy0); _wall(occ, RES, 0, cy1, W, cy1)
    rooms = []
    for (ya, yb, ywall) in [(0.15, cy0, cy0), (cy1, H - 0.15, cy1)]:
        x = 0.15
        while x < W - 2.5:
            w = float(rng.uniform(3.0, 4.2))
            w = min(w, W - 0.15 - x)
            if x + w < W - 0.2:
                _wall(occ, RES, x + w, ya, x + w, yb)
            d = float(rng.uniform(x + 0.4, x + w - 1.3))          # 0.9 m door
            _rect(occ, RES, d, ywall - 0.1, d + 0.9, ywall + 0.1, 0)
            rooms.append((x, ya, x + w, yb, d))
            x += w
    # furniture inside every office, keeping the door clear
    for (xa, ya, xb, yb, d) in rooms:
        for _ in range(int(rng.integers(1, 4))):
            for _try in range(20):
                vert = rng.random() < 0.5
                dw, dh = (0.7, 1.4) if vert else (1.4, 0.7)
                px = float(rng.uniform(xa + 0.3, max(xa + 0.31, xb - dw - 0.3)))
                py = float(rng.uniform(ya + 0.3, max(ya + 0.31, yb - dh - 0.3)))
                near_door = (px < d + 1.2 and px + dw > d - 0.3 and
                             (abs(py - cy0) < 1.4 or abs(py + dh - cy0) < 1.4 or abs(py - cy1) < 1.4 or abs(py + dh - cy1) < 1.4))
                if near_door:
                    continue
                _rect(occ, RES, px, py, px + dw, py + dh)
                cx = px + dw / 2 + float(rng.uniform(-0.3, 0.3))
                cyy = py - 0.55 if rng.random() < 0.5 else py + dh + 0.1
                _rect(occ, RES, cx, cyy, cx + 0.45, cyy + 0.45)        # chair
                break
    # one or two fixed obstacles in the corridor (bin, plant), leaving >= 0.9 m
    for _ in range(int(rng.integers(1, 3))):
        px = float(rng.uniform(1.5, W - 1.5))
        side = rng.random() < 0.5
        py = cy0 + 0.1 if side else cy1 - 0.5
        _rect(occ, RES, px, py, px + 0.4, py + 0.4)
    return Grid(occ, RES, 0.0, 0.0, f"office_{seed}", {"scenario": "office", "rooms": rooms})


# ---------------------------------------------------------------- S2 U-shaped traps
def culdesac(seed: int) -> Grid:
    """Maze with U-shaped traps (dead ends) between the start and the goal. The
    goal lies behind the U: a reactive method that follows the gradient towards
    the goal drives into the U and stays in a local minimum. No prior map."""
    rng = np.random.default_rng(seed)
    W, H = 14.0, 12.0
    occ = np.zeros((int(H / RES), int(W / RES)), np.uint8)
    _border(occ, RES, W, H)
    traps = []
    # 2-3 staggered U traps whose mouth faces "down" (towards the start)
    n = int(rng.integers(2, 4))
    ys = np.linspace(3.2, 8.8, n)
    for k, yc in enumerate(ys):
        xc = float(rng.uniform(4.0, 10.0))
        uw = float(rng.uniform(1.8, 3.0))        # width of the U
        ud = float(rng.uniform(1.4, 2.4))        # depth
        # bottom at the top, arms pointing down (mouth towards the start)
        _wall(occ, RES, xc - uw / 2, yc + ud / 2, xc + uw / 2, yc + ud / 2)
        _wall(occ, RES, xc - uw / 2, yc - ud / 2, xc - uw / 2, yc + ud / 2)
        _wall(occ, RES, xc + uw / 2, yc - ud / 2, xc + uw / 2, yc + ud / 2)
        traps.append((xc, yc, uw, ud))
    # loose partition walls
    for _ in range(int(rng.integers(2, 5))):
        x = float(rng.uniform(1.0, W - 3.0)); y = float(rng.uniform(1.0, H - 1.0))
        L = float(rng.uniform(1.0, 2.5))
        if rng.random() < 0.5:
            _wall(occ, RES, x, y, min(x + L, W - 0.2), y)
        else:
            _wall(occ, RES, x, y, x, min(y + L, H - 0.2))
    g = Grid(occ, RES, 0.0, 0.0, f"culdesac_{seed}", {"scenario": "culdesac", "traps": traps})
    return g


# ---------------------------------------------------------------- S3 warehouse
def warehouse(seed: int) -> Grid:
    """Warehouse: rows of shelves (0.8 m deep) with 1.6-2.0 m aisles; loose boxes
    and pedestrians are added per episode (sim2d)."""
    rng = np.random.default_rng(seed)
    W, H = 18.0, 13.0
    occ = np.zeros((int(H / RES), int(W / RES)), np.uint8)
    _border(occ, RES, W, H)
    y = 2.2
    while y < H - 2.4:
        x = 1.6
        while x < W - 3.0:
            L = float(rng.uniform(3.0, 5.5))
            L = min(L, W - 1.6 - x)
            _rect(occ, RES, x, y, x + L, y + 0.8)
            x += L + float(rng.uniform(1.4, 2.2))         # cross aisle
        y += 0.8 + float(rng.uniform(1.6, 2.0))
    return Grid(occ, RES, 0.0, 0.0, f"warehouse_{seed}", {"scenario": "warehouse"})


# ---------------------------------------------------------------- S4 real-room twins
def twin(name: str) -> Grid:
    """G4 map of the virtual robot in the Isaac Sim twin of a real room. Unknown
    (grey) cells are taken as occupied: they are not measured floor."""
    import yaml
    d = Path(MAPS)
    meta = yaml.safe_load(open(d / f"{name}.yaml"))
    im = np.array(Image.open(d / meta["image"]), dtype=np.uint8)
    im = np.flipud(im)                               # row 0 = minimum y
    p = (255 - im.astype(float)) / 255.0
    occ = (p > float(meta.get("free_thresh", 0.25))).astype(np.uint8)
    res = float(meta["resolution"])
    x0, y0 = float(meta["origin"][0]), float(meta["origin"][1])
    if abs(res - RES) > 1e-6:
        raise ValueError("expected a resolution of 0.05 m")
    # close one-pixel gaps in the walls (the G4 at 12.8 cm leaves slits)
    occ = ndimage.binary_closing(occ, structure=np.ones((2, 2))).astype(np.uint8)
    return Grid(occ, res, x0, y0, name, {"scenario": "twin"})


SCENARIOS = {
    "office": office,
    "culdesac": culdesac,
    "warehouse": warehouse,
}
TWINS = ["lab_twin", "dining_hall_twin"]
