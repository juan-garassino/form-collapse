"""ENDLESS LOOPS: seven unstable periodic orbits of Lorenz, each one closed line, hung one on the next in a closing spiral."""
import pathlib
import numpy as np
from page import *
from field import *
from forms import *
import chaos
from scipy.interpolate import CubicSpline

HERE = pathlib.Path(__file__).resolve().parent
# (turn word, seen from the other side: Lorenz is unchanged by (x, y) -> (-x, -y)), outermost loop first
CHAIN = [('LR', True), ('LLLLR', True), ('LLLRRR', False), ('LRR', False), ('LLRRR', False), ('LRRR', False), ('LLRR', True)]
AZIM, ELEV, D_AZIM, D_ELEV = 164.252, 38.006, -2.495, -0.713   # one view, turning a little from loop to loop
PIVOT = -1.246 + -31.004j                                  # centre of the spiral, in units of the first loop
SCALE, TURN, TILT = 0.8114, -60.849, 82.541                 # each loop is this much smaller, and turned this far
HOLE = 9.0                                              # mm: nearer the still point the turns are too close for the pen
SIDE = [1, 1, 1]                                        # which lobe the caught trajectory unwinds in


def fine(q, n=2600):
    """The computed closed orbit, resampled smoothly (periodic cubic through the integration points)."""
    q = np.vstack([q[:-1], q[:1]]); t = np.linspace(0, 1, len(q))
    return CubicSpline(t, q, bc_type="periodic")(np.linspace(0, 1, n))


def place(q, j):
    """Orbit points (x, y, z) seen from the view of link j and set into the spiral."""
    p, _ = chaos.view(q - np.array([0, 0, 25]), AZIM + D_AZIM * j, ELEV + D_ELEV * j)
    z = (p[:, 0] + 1j * p[:, 1] - PIVOT) * SCALE**j * np.exp(1j * np.radians(TILT + TURN * j))
    return np.column_stack([z.real, z.imag])


def land(w, loop, gap=1.0, ease=36.0):
    """The last approach: once nearer than `gap` mm to the loop, slide onto it over `ease` mm and stop there (a tangent join)."""
    d, k = cKDTree(loop).query(w); arc = np.r_[0, np.cumsum(np.hypot(*np.diff(w, axis=0).T))]
    first = np.flatnonzero(d > gap)[-1] + 1; t = np.clip((arc - arc[first] + ease / 2) / ease, 0, 1); t = t**3 * (10 - 15 * t + 6 * t * t)
    end = np.flatnonzero(t >= 1)[0] + 1
    return (w * (1 - t[:, None]) + loop[k] * t[:, None])[:end]


def piece():
    orbits, c = np.load(HERE / "orbits.npz"), np.load(HERE / "catch.npz")
    L = [place(fine(orbits[w]) * ([-1, -1, 1] if other else [1, 1, 1]), j) for j, (w, other) in enumerate(CHAIN)]
    lo, hi = np.min([p.min(0) for p in L], 0), np.max([p.max(0) for p in L], 0)
    s = min(258 / (hi[0] - lo[0]), 174 / (hi[1] - lo[1])); mm = lambda p: (p - (lo + hi) / 2) * s
    L = [mm(p) for p in L]
    still = mm(place(c["still"][None] * SIDE, 0))[0]; w = mm(place(c["path"] * SIDE, 0))
    w = land(w[np.flatnonzero(np.hypot(*(w - still).T) < HOLE)[-1] + 1:], densify(L[0], 0.05))
    return {"layers": [("loops", BLACK, L[1:]), ("the held loop and its catch", RED, [L[0], w])],
            "bounds": (-133.5, -90, 133.5, 90)}
