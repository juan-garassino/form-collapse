"""FATE MAP, r03 / opus. One line joins the starting points that end equally far from home.

The page is a tilted window on the upright plane through both eyes of the Lorenz system. Every point starts there, runs for T, and is
scored by its distance from home (one eye). A push acts only close to home. Towards the edge of the sheet the start is known less and less
well: its fate is averaged over a wider patch and finally says nothing, so every line turns back by itself. Lines made only by that fading are left out."""
import numpy as np
import chaos
from page import *
from field import *
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter

from pathlib import Path  # after field: matplotlib has a Path too

HERE = Path(__file__).parent
R = 72 ** 0.5
HOME = np.array([R, R, 27.0])                        # the held eye: a fixed point the free system always leaves
T, GAIN, REACH = 1.42, 5.0, 4.4                      # running time; strength of the push; how near home it acts
SCALE, TILT, AT = 0.15, -76.0, (29.0, 13.0)          # system units per mm; tilt of the window (degrees); where home sits on the page (mm)
BLUR = np.geomspace(4.0, 11.5, 6)                     # mm: how well a start is known, middle of the sheet to its edge
UNKNOWN = 10.0                                       # the fate given to a start that is not known at all
OVAL, FADE = 2.7, (0.62, 1.12)                       # shape of the edge (2 = ellipse); where knowledge starts to fade and where it is gone
ROUND = 6.0                                          # mm^2: how long the tips of folds are let to round themselves
N, PAD = 1250, 34.0                                  # grid columns; mm computed beyond the frame
STEPS = np.r_[[1.4] * 11, 1.6, 1.9, 2.2, 2.5, 2.8, 2.8]     # the step between lines widens smoothly above 18, where the map is steep
LEVELS = np.r_[0.12, 0.45, 1.3, 2.6, 2.6 + np.cumsum(STEPS)]   # distance from home at time T; the first three are the quiet rings
FADED = 15.0                                         # below this, a loop around the whole drawing is mostly the work of the fading and is left out
VIEW = (-125.5, -81.9, 117.5, 81.9)                  # the part of the window that is shown
NEAR, FAR = 10.0, 18.0                                # pen changes


def fate(X, Y, dt=0.005):
    key = repr((T, GAIN, REACH, SCALE, TILT, AT, X.shape, PAD)); f = HERE / "fate.npz"
    if f.exists():
        with np.load(f) as z:
            if str(z["key"]) == key: return z["F"].astype(float)
    a = np.radians(TILT); x, y = X - AT[0], Y - AT[1]
    u = 12 + SCALE * (x * np.cos(a) - y * np.sin(a)); z = 27 + SCALE * (x * np.sin(a) + y * np.cos(a))
    p = np.stack([u / 2 ** 0.5, u / 2 ** 0.5, z], -1)
    for _ in range(int(round(T / dt))):
        d = HOME - p; p = chaos.step("lorenz", p, dt, GAIN * d * np.exp(-(d ** 2).sum(-1, keepdims=True) / REACH ** 2))
    F = np.linalg.norm(p - HOME, axis=-1); np.savez_compressed(f, F=F.astype("f4"), key=key)
    return F


def ramp(q, a, b):
    k = np.clip((q - a) / (b - a), 0, 1); return k ** 3 * (10 - 15 * k + 6 * k * k)


def known(F, X, Y):
    """The map as far as it can be known: blurred by a width that grows smoothly outwards, then fading to one value."""
    mm = X[0, 1] - X[0, 0]; q = (np.abs(X / 133.5) ** OVAL + np.abs(Y / 90) ** OVAL) ** (1 / OVAL)
    n = np.arange(len(BLUR)); c = CubicSpline(n, np.array([gaussian_filter(F, b / mm) for b in BLUR]), axis=0).c
    g = ramp(q, 0.6, 1.0) * (len(n) - 1); i = np.minimum(g.astype(int), len(n) - 2); w = g - i; r, s = np.indices(i.shape)
    V = sum(c[k][i, r, s] * w ** (3 - k) for k in range(4))
    return UNKNOWN + (V - UNKNOWN) * (1 - ramp(q, *FADE))


def rounded(V, mm):
    """Mean-curvature flow of the whole map: every line draws in its own sharp tips, and lines can still never cross."""
    for _ in range(int(round(ROUND / (0.2 * mm * mm)))):
        W = np.pad(V, 1, mode="edge"); c = W[1:-1, 1:-1]
        x, y = (W[1:-1, 2:] - W[1:-1, :-2]) / 2, (W[2:, 1:-1] - W[:-2, 1:-1]) / 2
        xx, yy = W[1:-1, 2:] - 2 * c + W[1:-1, :-2], W[2:, 1:-1] - 2 * c + W[:-2, 1:-1]
        xy = (W[2:, 2:] - W[2:, :-2] - W[:-2, 2:] + W[:-2, :-2]) / 4
        V = V + 0.2 * (xx * y * y - 2 * x * y * xy + yy * x * x) / (x * x + y * y + 1e-7)
    return V


def cut(V, X, Y, levels):
    """Level lines, without the loops around the whole drawing (wider than 200 mm) that the fading makes: 11.0, 12.4 and 13.8."""
    return [q for lv in levels for q in level_lines(V, X, Y, [lv], minlen=30.0) if lv > FADED or np.ptp(q[:, 0]) < 200]


def piece():
    X, Y = grid((-133.5 - PAD, -90 - PAD, 133.5 + PAD, 90 + PAD), N); V = rounded(known(fate(X, Y), X, Y), X[0, 1] - X[0, 0]); lv = LEVELS
    return {"layers": [("ends near home", RED, cut(V, X, Y, lv[lv < NEAR])), ("ends between", BLACK, cut(V, X, Y, lv[(lv >= NEAR) & (lv < FAR)])),
                       ("ends far away", BLUE, cut(V, X, Y, lv[lv >= FAR]))], "bounds": VIEW}
