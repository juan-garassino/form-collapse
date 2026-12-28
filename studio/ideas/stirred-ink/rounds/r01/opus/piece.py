"""STIRRED INK, r01 / opus. One line is a thread of fluid: everything on it was laid down together before the stirring began.

Two stirrers take turns, three rounds. Three round pools lie in banded water. Two sit on the calm points of the stirring and come out as
they went in; the third sits on the point between them that tears, and is drawn out into one long ribbon that wraps both."""
import sys
from pathlib import Path as File
import numpy as np
sys.path.insert(0, str(File(__file__).parent))
import sim
from page import *
from field import *

HERE = File(__file__).parent
STIRRERS = [((-82.0, 40.0), 0.60 * np.pi, 58.0), ((80.0, -16.0), 0.62 * np.pi, 60.0)]   # centre (mm), turn at the centre, core radius (mm)
ROUNDS = 3
DROP, DROP_RINGS = 30.0, [0.22, 0.44, 0.65, 0.84, 1.0]      # radius of the torn pool (mm); its rings
LEFT, RIGHT = (2.5, 5.5, 8.5, 11.2, 13.5), (3.0, 7.5, 12.0, 16.5, 20.5, 24.0, 27.0, 29.5)   # rings of the calm pools (mm)
ANGLE, STEP, CLEAR, SPREAD = 65.0, 5.4, 6.3, 2.2                    # bands of the water: direction, spacing (mm), room left beside the torn pool, diffusion (mm)
N, HALF, CELL = 1500, 300.0, 1.0


def ring(fn, n=40000, step=0.1):
    """A closed curve given by fn(angle array), sampled evenly along its length."""
    p = np.column_stack(fn(np.linspace(0, 2 * np.pi, n + 1))); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, d[-1], int(d[-1] / step) + 2); return np.column_stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])])


def build():
    from matplotlib.path import Path
    from scipy.ndimage import map_coordinates
    key = repr((STIRRERS, ROUNDS, DROP, LEFT, RIGHT, ANGLE, N, HALF, CELL, 6)); f = HERE / "stirred.npz"
    if f.exists():
        with np.load(f) as z:
            if str(z["key"]) == key: return {k: z[k] for k in z.files}
    pts = sim.fixed_points(STIRRERS); calm = sorted((p for p, t in pts if abs(t) < 2), key=lambda p: p[0]); tear = [p for p, t in pts if t > 2][0]
    print("fixed points (point, trace):", [(p.round(1).tolist(), round(t, 3)) for p, t in pts])
    eyes = []
    for p, radii in zip(calm, (LEFT, RIGHT)):
        for r in radii:
            c, miss = sim.calm_curve(p, r, STIRRERS, 2.6, order=6); print("calm ring", r, "misfit mm", round(miss, 3)); eyes.append(c)
    outer = [eyes[len(LEFT) - 1], eyes[-1]]
    g = np.arange(-HALF, HALF + CELL / 2, CELL); GX, GY = np.meshgrid(g, g); inside = lambda c, x, y: Path(c).contains_points(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)
    bodies = [inside(c, GX, GY) for c in outer] + [np.hypot(GX - tear[0], GY - tear[1]) < DROP]
    t = np.radians(ANGLE); F0 = flow_around(GX * np.cos(t) + GY * np.sin(t), bodies)
    X, Y = grid((-143.5, -100, 143.5, 100), N); a, b = sim.unstir(X, Y, STIRRERS, ROUNDS)
    F = map_coordinates(F0, [(b + HALF) / CELL, (a + HALF) / CELL], order=1, mode="nearest")
    out = dict(F=F.astype("f4"), eyes=np.array(eyes), tear=tear, held=np.array([F0[m].mean() for m in bodies]), key=key)
    print("held", out["held"].round(2), "gap to torn pool mm", [round(float(np.hypot(*(c - tear).T).min()) - DROP, 2) for c in outer])
    np.savez_compressed(f, **out); return out


def roll(q):
    """A loop that leaves the frame starts outside it, so the pen never lifts inside the sheet."""
    out = (np.abs(q[:, 0]) > 133.5) | (np.abs(q[:, 1]) > 90)
    if np.hypot(*(q[0] - q[-1])) > 1e-6 or not out.any(): return q
    k = int(np.argmax(out)); return np.vstack([q[k:-1], q[:k + 1]])


def piece():
    s = build(); X, Y = grid((-143.5, -100, 143.5, 100), N); tx, ty = s["tear"]
    h = s["held"][2]; k = CLEAR + STEP * np.arange(60); lv = np.r_[h - k[::-1], h + k]   # bands counted outwards from the torn pool
    ribbon = [ring(lambda t, r=r * DROP: sim.stir(tx + r * np.cos(t), ty + r * np.sin(t), STIRRERS, ROUNDS)) for r in DROP_RINGS]
    # the water has diffused a little, so its finest wrinkles are gone; not beside a pool, whose edge stays exact
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    F = s["F"].astype(float); mm = X[0, 1] - X[0, 0]; w = np.ones(X.shape); q = np.column_stack([X.ravel(), Y.ravel()])
    for edge, near, ease in ((ribbon[-1], 1.0, 6.0), (s["eyes"][len(LEFT) - 1], 0.0, 3.0), (s["eyes"][-1], 0.0, 3.0)):
        far = cKDTree(edge[::2]).query(q, distance_upper_bound=8.0)[0].reshape(X.shape); t = np.clip((far - near) / ease, 0, 1); w *= t * t * (3 - 2 * t)
    F = (1 - w) * gaussian_filter(F, 0.3 / mm) + w * gaussian_filter(F, SPREAD / mm)
    water = [roll(smooth(q, 0.8)) for q in level_lines(F, X, Y, lv, minlen=14.0)]
    return {"layers": [("water", BLUE, water), ("torn pool", BLACK, ribbon), ("calm pools", RED, list(s["eyes"]))], "bounds": (-133.5, -90, 133.5, 90)}
