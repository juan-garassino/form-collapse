"""BROKEN HEARTBEAT, r01. One line joins all the points of the tissue that are at the same strength of the beat at this instant."""
import os
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from page import *
from field import *

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE = 0.0                                   # which instant of the beat is drawn (turns all whirls together)
FINE, EASE = 4, 1.1                          # grid refinement; softening of the collision seams, world units
LEVELS = np.arange(-.78, .8, .12)
RED, BLACK, BLUE = "#c8102e", "#111111", "#1f4fb4"


def piece():
    d = np.load(os.path.join(HERE, "beat.npz"))
    A, X, Y = d["A"], d["X"], d["Y"]
    u = (A * np.exp(1j * PHASE)).real.astype(float)
    dx = X[0, 1] - X[0, 0]
    u = zoom(gaussian_filter(u, EASE / dx), FINE, order=3, grid_mode=False)
    xs, ys = np.linspace(0, X.max(), u.shape[1]), np.linspace(0, Y.max(), u.shape[0])
    # stay clear of the walls of the simulated tissue: the page is a window into it
    w = X.max() - 6; h = w * 180 / 267
    y0 = (Y.max() - h) / 2
    ix, iy = (xs >= 3) & (xs <= 3 + w), (ys >= y0) & (ys <= y0 + h)
    XX, YY = np.meshgrid(xs[ix], ys[iy])
    F = u[np.ix_(iy, ix)]
    pick = lambda lv: level_lines(F, XX, YY, lv, minlen=9.0)
    layers = [("resting tissue", BLUE, pick(LEVELS[LEVELS < -.33])),
              ("the front, rising and falling", BLACK, pick(LEVELS[abs(LEVELS) < .33])),
              ("contracted tissue", RED, pick(LEVELS[LEVELS > .33]))]
    return {"layers": layers, "bounds": (XX.min(), YY.min(), XX.max(), YY.max())}
