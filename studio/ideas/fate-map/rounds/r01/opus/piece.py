"""FATE MAP, r01 / opus. One line joins the starting points that end equally far from home.

The page is a tilted window on the upright plane through both eyes of the Lorenz system. Every point starts there, runs for T, and is
scored by its distance from home (the right eye). A push acts only close to home; without it almost no start would end there."""
import numpy as np
import chaos
from page import *
from field import *
from forms import *

from pathlib import Path  # after forms: matplotlib has a Path too

HERE = Path(__file__).parent
R = 72 ** 0.5
HOME = np.array([R, R, 27.0])                        # the right eye: a fixed point the free system always leaves
T, GAIN, REACH = 1.5, 5.0, 4.2                       # running time; strength of the push; how near home it acts
SCALE, TILT, AT = 0.206, -27.0, (0.2, 25.6)          # system units per mm; tilt of the window (degrees); its centre
BLUR = 3.8                                           # mm: a start is only known this well, so its fate is an average
N, PAD = 1100, 12.0                                  # grid columns; mm computed beyond the frame
RINGS = [0.12, 0.45, 1.3]                            # quiet rings inside the island
LEVELS = np.arange(2.9, 60, 1.6)                     # distance from home at time T
NEAR, FAR = 7.5, 18.5                                # pen changes


def fate(X, Y, dt=0.005):
    key = repr((T, GAIN, REACH, SCALE, TILT, AT, X.shape, PAD)); f = HERE / "fate.npz"
    if f.exists():
        with np.load(f) as z:
            if str(z["key"]) == key: return z["F"].astype(float)
    a = np.radians(TILT); u = AT[0] + SCALE * (X * np.cos(a) - Y * np.sin(a)); z = AT[1] + SCALE * (X * np.sin(a) + Y * np.cos(a))
    p = np.stack([u / 2 ** 0.5, u / 2 ** 0.5, z], -1)
    for _ in range(int(round(T / dt))):
        d = HOME - p; p = chaos.step("lorenz", p, dt, GAIN * d * np.exp(-(d ** 2).sum(-1, keepdims=True) / REACH ** 2))
    F = np.linalg.norm(p - HOME, axis=-1); np.savez_compressed(f, F=F.astype("f4"), key=key)
    return F


def roll(q):
    """A loop that leaves the frame starts outside it, so the pen never lifts at the tip of a fold."""
    out = (np.abs(q[:, 0]) > 133.5) | (np.abs(q[:, 1]) > 90)
    if np.hypot(*(q[0] - q[-1])) > 1e-6 or not out.any(): return q
    k = int(np.argmax(out)); return np.vstack([q[k:-1], q[:k + 1]])


def piece():
    from scipy.ndimage import gaussian_filter
    X, Y = grid((-133.5 - PAD, -90 - PAD, 133.5 + PAD, 90 + PAD), N); mm = X[0, 1] - X[0, 0]
    F = gaussian_filter(fate(X, Y), BLUR / mm)
    cut = lambda lv: [roll(q) for q in level_lines(F, X, Y, lv, minlen=14.0)]
    lv = np.r_[RINGS, LEVELS]
    return {"layers": [("ends near home", RED, cut(lv[lv < NEAR])), ("ends between", BLACK, cut(lv[(lv >= NEAR) & (lv < FAR)])),
                       ("ends far away", BLUE, cut(lv[lv >= FAR]))], "bounds": (-133.5, -90, 133.5, 90)}
