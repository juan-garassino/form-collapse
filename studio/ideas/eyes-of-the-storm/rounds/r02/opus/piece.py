"""EYES OF THE STORM, second round: one closed path of the Lorenz flow round its two still points, under a steady push that changes
from strand to strand. The push lets one loop grow and shrinks the other, so the ribbon never turns over."""
import numpy as np
from scipy.interpolate import CubicSpline
from page import *
from field import *
from forms import *
from pathlib import Path  # after field, which exports a different Path

HERE = Path(__file__).resolve().parent
PUSH = np.arange(-35, 31, 5)                           # the steady push on x, one strand each: fourteen, in even steps
AZIM, ELEV, NEAR, ROLL = -31.5, 7.0, 26.6, -49.0     # where the eye stands (NEAR: distance in the flow's units)
DISC = 3.4                                            # radius of the ball at each still point, in the flow's units

DATA = np.load(HERE / "pushed.npz"); FLIP = np.array([-1, -1, 1.0])
SIZES = np.arange(-36, 37)                            # a push the other way gives the same path turned half round the z axis
BACK = DATA["path"][1:] * FLIP; BACK = np.concatenate([BACK[:, 400:800], BACK[:, :401]], 1)
PATH = CubicSpline(SIZES, np.concatenate([BACK[::-1], DATA["path"]]).astype(float))
EYES = CubicSpline(SIZES, np.concatenate([(DATA["eyes"][1:] * FLIP)[:, ::-1][::-1], DATA["eyes"]]))


def see(p):
    """Perspective view (page xy) and magnification."""
    a, e, r = np.radians([AZIM, ELEV, ROLL]); p = np.asarray(p, float) - [0, 0, 25]
    f = -np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); right = np.array([-np.sin(a), np.cos(a), 0]); up = np.cross(right, f)
    m = NEAR / (NEAR + p @ f); x, y = p @ right * m, p @ up * m
    return np.stack([np.cos(r) * x - np.sin(r) * y, np.sin(r) * x + np.cos(r) * y], -1), m


def fine(q, n=6000):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; q[-1] = q[0]
    return CubicSpline(s, q, bc_type="periodic")(np.linspace(0, s[-1], n))


def eye(side, unit, near=0.62, far=1.35, lean=9.0):
    """Rings from the rim (centred on the still point without push) inward; each centre is the still point under a little more push. Starts are spread round."""
    c0, m = see(EYES(0)[side]); R, rings, q = DISC * m, [], DISC * m; t = np.linspace(0, 2 * np.pi, 721)
    drift = np.hypot(*(c0 - see(EYES(lean)[side])[0])) / R      # rings crowd by this share on one side
    while q > 1.2 * unit:
        k = 1 - q / R; t = t + 2.4; c = see(EYES(lean * k)[side])[0]; rings.append(c + q * np.column_stack([np.cos(t), np.sin(t)]))
        q -= unit * (near + (far - near) * k) / (1 - drift)
    return rings


def piece():
    path = {p: fine(see(PATH(p))[0]) for p in PUSH}
    P = np.vstack(list(path.values())); lo, hi = P.min(0), P.max(0); h = max(hi[1] - lo[1], (hi[0] - lo[0]) * 180 / 267) * 1.03; w = h * 267 / 180
    mid = (lo + hi) / 2; b = (mid[0] - w / 2, mid[1] - h / 2, mid[0] + w / 2, mid[1] + h / 2); unit = h / 180          # one mm on paper
    return {"layers": [("the path under a steady push", BLACK, [path[p] for p in PUSH if p != 0]),
                       ("the path without push and its two still points", RED, [path[0]] + eye(0, unit) + eye(1, unit))], "bounds": b}
