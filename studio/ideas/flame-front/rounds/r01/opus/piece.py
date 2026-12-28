"""Flame Front: a burning ring, drawn with time running inwards.

One line joins every place and moment where the front had the same slope. Angle is position along the ring, distance from the
eye is time (outside is the beginning). Outside, the Kuramoto-Sivashinsky cells split and merge freely; from about 90 mm
inwards a weak feedback asks for one of the equation's own waves, and the threads fall in step and wind into the eye.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from scipy.interpolate import RectBivariateSpline
from field import *
import sim

W, H = 267.0, 180.0
EYE = (108.0, 84.0)
STEPS = (0.33, 0.97, 1.52, 2.02, 2.5)      # slope levels, both sides of the held wave's mean
BLUE, BLACK, RED = "#1c4fa3", "#111111", "#c0122d"


def slope(X, Y):
    if not (HERE / "front.npz").exists():
        raise SystemExit("run sim.py first")
    d = np.load(HERE / "front.npz"); x, t, u = d["x"], d["t"], d["u"].astype(float)
    n = len(x); L = x[1] * n; pad = 8
    xx = np.arange(-pad, n + pad) * x[1]
    f = RectBivariateSpline(t, xx, np.take(u, np.arange(-pad, n + pad) % n, axis=1))
    r = np.hypot(X - EYE[0], Y - EYE[1]); a = (np.arctan2(Y - EYE[1], X - EYE[0])) % (2 * np.pi)
    return f.ev(np.clip(sim.when(np.maximum(r, sim.R0)), 0, sim.T), a / (2 * np.pi) * L)


def piece():
    X, Y = grid((0, 0, W, H), 1500)
    F = slope(X, Y)
    def lines(levels):
        return [smooth(q, 0.6) for q in level_lines(F, X, Y, levels, minlen=13.0)]
    c = sim.C
    return {"layers": [
        ("leaning back", BLUE, lines([c - s for s in STEPS[1:]])),
        ("nearly level", BLACK, lines([c - STEPS[0], c + STEPS[0]])),
        ("leaning forward", RED, lines([c + s for s in STEPS[1:]])),
    ], "bounds": (0, 0, W, H)}
