"""FATE MAP, r04 / opus. One line joins the starting points that end equally far from home.

The page is a turned window on the upright plane through both eyes of the Lorenz system. Every point starts there, runs for T = 1.5, and is
scored by its distance from home (one eye), where a push acts only close by. The map itself comes from simulate.py. The whole field runs off the page."""
from page import *
from field import *
from forms import *
import importlib.util
from pathlib import Path  # after forms: matplotlib has a Path too
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("fate_simulate", HERE / "simulate.py"); sim = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim)
BLUR = 3.6                                           # mm: a start is only known this well, so its fate is an average
ROUND = 5.0                                          # mm^2: how long every line is let to round its own sharp tips
STEPS = np.arange(2.6, 60, 1.6)                      # distance from home at time T: one line every 1.6
RINGS = [0.12, 0.45, 1.3]                            # quiet rings inside the island
ROOM = 1.5                                           # mm: a half-step line is drawn only if it keeps this far from the others all along, and runs off the page
SPECK = 9.0                                          # mm: a line that shows less than this at the edge of the page is left out
UP = 2.5                                             # mm: the page is moved up this much on the map
NEAR, FAR = 7.5, 18.5                                # pen changes


def rounded(V, mm):
    """Mean-curvature flow of the whole map: every line draws in its own sharp tips, and lines can still never cross."""
    for _ in range(int(round(ROUND / (0.2 * mm * mm)))):
        W = np.pad(V, 1, mode="edge"); c = W[1:-1, 1:-1]
        x, y = (W[1:-1, 2:] - W[1:-1, :-2]) / 2, (W[2:, 1:-1] - W[:-2, 1:-1]) / 2
        xx, yy = W[1:-1, 2:] - 2 * c + W[1:-1, :-2], W[2:, 1:-1] - 2 * c + W[:-2, 1:-1]
        xy = (W[2:, 2:] - W[2:, :-2] - W[:-2, 2:] + W[:-2, :-2]) / 4
        V = V + 0.2 * (xx * y * y - 2 * x * y * xy + yy * x * x) / (x * x + y * y + 1e-7)
    return V


def roll(q):
    """A loop that leaves the frame starts outside it, so the pen never lifts at the tip of a fold."""
    out = (np.abs(q[:, 0]) > 133.5) | (np.abs(q[:, 1] - UP) > 90)
    if np.hypot(*(q[0] - q[-1])) > 1e-6 or not out.any(): return q
    k = int(np.argmax(out)); return np.vstack([q[k:-1], q[:k + 1]])


def shown(q):
    return q[(np.abs(q[:, 0]) < 133.5) & (np.abs(q[:, 1] - UP) < 90)]


def seen(q):
    """Length on the page, mm."""
    m = (q[1:] + q[:-1]) / 2; on = (np.abs(m[:, 0]) < 133.5) & (np.abs(m[:, 1] - UP) < 90)
    return np.hypot(*np.diff(q, axis=0).T)[on].sum()


def piece():
    from scipy.spatial import cKDTree
    X, Y = sim.page(); mm = X[0, 1] - X[0, 0]
    with np.load(HERE / "fate.npz") as z: F = z["F"].astype(float)
    V = rounded(gaussian_filter(F, BLUR / mm), mm)
    L = [(l, roll(q)) for l in np.r_[RINGS, STEPS] for q in level_lines(V, X, Y, [l], minlen=45.0) if seen(q) > SPECK]
    near = cKDTree(np.vstack([q for _, q in L]))          # half steps, whole lines only, where the country is calm enough
    L += [(l, roll(q)) for l in STEPS + 0.8 for q in level_lines(V, X, Y, [l], minlen=60.0) if seen(q) > SPECK and len(shown(q)) < len(q) and near.query(shown(q))[0].min() > ROOM]
    pen = lambda a, b: [q for l, q in L if a <= l < b]
    return {"layers": [("ends near home", RED, pen(0, NEAR)), ("ends between", BLACK, pen(NEAR, FAR)), ("ends far away", BLUE, pen(FAR, 99))],
            "bounds": (-133.5, UP - 90, 133.5, UP + 90)}
