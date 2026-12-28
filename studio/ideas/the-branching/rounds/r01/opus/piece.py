"""THE BRANCHING. The logistic map x -> 1 - a x^2, followed while its growth a increases from left to right.

A line joins all states that miss themselves by the same amount after a few steps (2, then 4, then 8 as the river divides).
Where the miss is nothing the state repeats for ever: that is the white river. Red is the one state control holds, straight through.
World units are millimetres on the sheet, origin at the bottom-left of the drawing (267 x 180).
"""
from page import *
from field import *
from forms import *
import chaos  # noqa: F401  (kit convention; this sheet uses the logistic map, written out below)
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d

W, H = 267.0, 180.0
BASE, TOP = -1.08, 0.485          # sheet's bottom and top, as distance of the state from the held one
OPEN, WIDTH = 10.0, 6.0           # the vertical scale is opened around the held state, by hand
FORKS = ([-.1, 0, .17, .40, .57, .69, 1, 1.1], [.35, .5, .75, 1.25, 1.368, 1.4012, 1.78, 1.88])  # where on the sheet each growth sits
STEEP = 2.2                      # above this steepness (mm per mm) the miss is divided by its slope: the nudge needed instead of the miss
FIRST, STEP, GROW = 1.9, 1.5, .10
SOFT, SLOPE_OVER, HOLD = 1.6, 3.0, 4.5
NEAR, LATE = (3.0, 20.0), (.60, .92)


def growth(u):
    v = np.linspace(-.1, 1.1, 3000)
    return np.interp(u, v, gaussian_filter1d(PchipInterpolator(*FORKS)(v), 60, mode="nearest"))


def ease(u, p, q):
    t = np.clip((u - p) / (q - p), 0, 1); return t**3 * (10 - 15 * t + 6 * t * t)


def held_state(a):
    return (-1 + np.sqrt(1 + 4 * a)) / (2 * a)


def field(cell=.125):
    pad = 6.0
    x = np.arange(-pad, W + pad + cell / 2, cell); y = np.arange(-pad, H + pad + cell / 2, cell); u = x / W; a = growth(u)
    scale = (H - 2 * OPEN) / (TOP - BASE); y0 = OPEN - BASE * scale      # page height of the held state
    s = np.linspace(-260, 260, 20001); state = np.interp(y - y0, s + OPEN * np.tanh(s / WIDTH), s) / scale
    X = held_state(a)[None] + state[:, None]; z = X.copy(); after = {}
    for n in range(1, 9):
        z = np.clip(1 - a * z * z, -4, 4)
        if n in (2, 4, 8): after[n] = z.copy()
    f = after[2] + ease(u, .18, .40) * (after[4] - after[2])
    q = np.zeros_like(a); c = np.minimum(a, 1.395); far = np.full(X.shape, 1e9)   # the river itself: the orbit the system settles on
    for n in range(2016):
        q = 1 - c * q * q
        if n >= 2000: far = np.minimum(far, np.abs(state[:, None] - (q - held_state(c))[None]) * scale)
    near = gaussian_filter(1 - ease(far, *NEAR), 3.0 / cell)
    f = f + (ease(u, .38, .64) * near + ease(u, *LATE) * (1 - near)) * (after[8] - f)   # eight steps: first along the river, then everywhere
    beyond = np.maximum(X - 1, (1 - c)[None] - X) * scale                # the banks, outside the reach of the river: two steps are enough
    f = f + ease(beyond, -1.0, 5.0) * (after[2] - f)
    G = (f - X) * scale; gy, gx = np.gradient(G, cell)
    G = G / np.sqrt(1 + gaussian_filter(gx**2 + gy**2, SLOPE_OVER / cell) / STEEP**2)
    G = gaussian_filter(G, SOFT / cell); row = np.array([np.interp(y0, y, G[:, i]) for i in range(len(x))])
    G = G - row[None] * np.exp(-((y - y0)[:, None] / 3) ** 2)           # the held state misses by nothing
    G = G * (1 - np.exp(-((y - y0)[:, None] / HOLD) ** 2))               # the reach of the hold: a clear channel, by hand
    return G, x, y, y0


def worth(p):
    """Leave out scraps: slivers cut by the sheet's edge and loops too thin for the pen."""
    q = densify(p, .25); q = q[(q[:, 0] > 0) & (q[:, 0] < W) & (q[:, 1] > 0) & (q[:, 1] < H)]
    if len(q) * .25 < 14: return False
    if np.hypot(*(p[0] - p[-1])) > 1e-6: return True
    area = abs(np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1])) / 2
    return area / (len(densify(p, .25)) * .125) > .9        # mean width in mm


def piece():
    G, x, y, y0 = field(); X, Y = np.meshgrid(x, y); L = [FIRST]
    while L[-1] < 150: L.append(L[-1] + STEP * (1 + GROW * len(L)))
    up = level_lines(G, X, Y, L, minlen=9.0); up = [p for p in up if worth(p)]; down = [p for p in level_lines(-G, X, Y, L, minlen=9.0) if worth(p)]
    return {"layers": [("misses upward", "#141414", up), ("misses downward", "#1f4fae", down),
                       ("held", "#c8102e", [np.array([[0, y0], [W, y0]])])], "bounds": (0, 0, W, H)}
