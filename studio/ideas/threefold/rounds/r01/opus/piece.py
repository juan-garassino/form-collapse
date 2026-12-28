"""THREEFOLD: where a point ends. Each line joins starting points that the Thomas flow carries to the same height on its symmetry axis."""
from pathlib import Path as File
import numpy as np
from page import *
from field import *
from field import level_lines

HERE = File(__file__).resolve().parent
STEPS, SHIFT = 26, 0.5                               # height steps over the range, where the first one sits
HIGH, LOW = 9, 3                                     # lines from HIGH up are black, from LOW down red, blue between
SMALL = 6.0                                          # mm: closed specks shorter than this are left out


def piece():
    d = np.load(HERE / "field.npz"); F, x, y = d["F"].astype(float), d["x"], d["y"]; X, Y = np.meshgrid(x, y)
    w, cx, cy = (x[-1] - x[0]) / 1.02, x.mean(), y.mean(); h = w * 180 / 267; mm = h / 180
    lo, hi = np.percentile(F, [0.5, 99.5]); gap = (hi - lo) / STEPS
    pens = {BLACK: [], RED: [], BLUE: []}
    for k in range(-24, 24):
        pens[BLACK if k >= HIGH else RED if k <= LOW else BLUE] += level_lines(F, X, Y, [(k + SHIFT) * gap], minlen=SMALL * mm)
    names = {BLACK: "starts that end high", RED: "starts that end low", BLUE: "starts that end between"}
    return {"layers": [(names[c], c, s) for c, s in pens.items()], "bounds": (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)}
