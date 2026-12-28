"""EYES OF THE STORM: one closed path of the Lorenz flow round its two still points, drawn at six heats, seen from close by."""
import numpy as np
from scipy.interpolate import CubicSpline
from page import *
from field import *
from forms import *
from pathlib import Path  # after field, which exports a different Path
import chaos

HERE = Path(__file__).resolve().parent
HEATS = [24.75, 26.25, 28.0, 30.25, 33.0, 36.25]      # first: the still points begin to repel; 28: Lorenz's own; gaps widen smoothly
AZIM, ELEV, NEAR, ROLL = -10.5, -3.2, 32.1, -49.8     # where the eye stands (NEAR: distance in the flow's units), chosen by a search
DISC = 4.0                                            # radius of the ball at each still point, in the flow's units


def see(p):
    """Perspective view (page xy) and magnification."""
    a, e, r = np.radians([AZIM, ELEV, ROLL]); p = np.asarray(p, float) - [0, 0, 27]
    f = -np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); right = np.array([-np.sin(a), np.cos(a), 0]); up = np.cross(right, f)
    m = NEAR / (NEAR + p @ f); x, y = p @ right * m, p @ up * m
    return np.stack([np.cos(r) * x - np.sin(r) * y, np.sin(r) * x + np.cos(r) * y], -1), m


def fine(q, n=6000):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; q[-1] = q[0]
    return CubicSpline(s, q, bc_type="periodic")(np.linspace(0, s[-1], n))


def still(side, r):
    c = side * np.sqrt(8 / 3 * (r - 1)); return np.array([c, c, r - 1])


def eye(side, unit, near=0.55, far=1.25, cool=26.8):
    """Rings from the rim (centred on the still point at heat 28) inward; each centre is the still point at a slightly lower heat."""
    m = see(still(side, 28.0))[1]; R, rings, q = DISC * m, [], DISC * m; t = np.linspace(0, 2 * np.pi, 721)
    drift = np.hypot(*(see(still(side, 28.0))[0] - see(still(side, cool))[0])) / R      # rings crowd by this share on one side
    while q > 1.2 * unit:
        k = 1 - q / R; c = see(still(side, 28.0 + (cool - 28.0) * k))[0]; rings.append(c + q * np.column_stack([np.cos(t), np.sin(t)]))
        q -= unit * (near + (far - near) * k) / (1 - drift)
    return rings


def piece():
    data = np.load(HERE / "family.npz"); path = {r: fine(see(q)[0]) for r, q in zip(data["heat"], data["path"]) if r in HEATS}
    P = np.vstack(list(path.values())); lo, hi = P.min(0), P.max(0); h = max(hi[1] - lo[1], (hi[0] - lo[0]) * 180 / 267) * 1.02; w = h * 267 / 180
    mid = (lo + hi) / 2; b = (mid[0] - w / 2, mid[1] - h / 2, mid[0] + w / 2, mid[1] + h / 2); unit = h / 180          # one mm on paper
    return {"layers": [("the path at five heats", BLACK, [path[r] for r in HEATS if r != 28.0]),
                       ("heat 28 and its two still points", RED, [path[28.0]] + eye(-1, unit) + eye(1, unit))], "bounds": b}
