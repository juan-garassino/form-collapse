"""WHIRL OF LIGHT, r01 / opus. Every line was a straight row of light states; it is drawn after TRIPS trips round a ring of mirrors.

The page is the plane of the light's complex amplitude (Ikeda map, U = 0.9). A trip turns weak light more than strong light, so the rows
are wound, stretched and folded back, but never cut and never crossed. The red row went through the still point, and still does."""
import sys
from pathlib import Path as P
sys.path.insert(0, str(P(__file__).parent))
import numpy as np
from page import *
from ring import trip, still, loose

TRIPS, TILT, GAP, STRAND = 2, 60.0, 0.14, 6          # trips; angle of the rows to the escape direction; row spacing; rows per strand
AT, SCALE = 1.321 - 0.44j, 50.0                       # what sits at the middle of the page; mm per unit of amplitude
COUNT, LANE = 46, 0.06                               # rows on each side of the red one; extra room beside it


def row(start, way, step=0.12, page=(140.0, 97.0)):
    """The image of one straight row, with points added wherever the image stretches or bends. Page mm."""
    s = np.sinh(np.linspace(-6, 6, 4001)) * 0.08
    for _ in range(14):
        z = start + way * s
        for _ in range(TRIPS): z = trip(z)
        q = (z - AT) * SCALE
        near = (np.abs(q.real) < page[0]) & (np.abs(q.imag) < page[1])
        d = np.abs(np.diff(q)); turn = np.abs(np.diff(np.unwrap(np.angle(np.diff(q))))); turn = np.r_[0, turn, 0]
        wide = (near[1:] | near[:-1] | (d > 5)) & ((d > step) | ((np.maximum(turn[1:], turn[:-1]) > 0.12) & (d > 0.01)))
        if not wide.any(): break
        s = np.sort(np.r_[s, 0.5 * (s[1:] + s[:-1])[wide]])
    return np.column_stack([q.real, q.imag])


def piece():
    z0 = still(); way = np.exp(1j * (loose(z0)[1][0] + np.radians(TILT)))
    out = {RED: [], BLACK: [], BLUE: []}
    for j in range(-COUNT, COUNT + 1):
        c = RED if j == 0 else BLACK if ((abs(j) - 1) // STRAND + (j < 0)) % 2 else BLUE
        out[c].append(row(z0 + 1j * way * (GAP * j + np.sign(j) * LANE), way))
    return {"layers": [("rows, odd strands", BLACK, out[BLACK]), ("rows, even strands", BLUE, out[BLUE]),
                       ("the row through the still point", RED, out[RED])], "bounds": (-133.5, -90, 133.5, 90)}
