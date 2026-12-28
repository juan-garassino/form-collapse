"""STRETCH AND FOLD. One black line is one trajectory lying in the Rossler sheet; its colour says how many times in a row it is lifted over the fold."""
from page import *
from field import *
from forms import *
import chaos
from pathlib import Path
from scipy.interpolate import RectBivariateSpline, CubicSpline
from scipy.optimize import brentq, linear_sum_assignment
from scipy.ndimage import maximum_filter, minimum_filter

HERE = Path(__file__).parent
SECTION, DT = 200.0, 0.01              # degrees; every lap is counted from this half-plane, where the sheet lies flat
AZ, EL, ROLL = 200.0, 50.0, -90.0      # the view, chosen by hand; rolled so the lifted sheet lies along the page
PITCH = 0.15                           # distance between neighbouring trajectories at the section
MM = 8.5                               # page mm per unit
CX, CY = -6.4, 1.38                     # page centre in view units
BOX = (CX - 133.5 / MM, CY - 90 / MM, CX + 133.5 / MM, CY + 90 / MM)
HALO = 2.1 / MM                        # clear air where the sheet passes behind itself
MERGE = 0.35 / MM
ease = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


class View(Camera):
    def __init__(self):
        super().__init__(AZ, EL); c, s = np.cos(np.radians(ROLL)), np.sin(np.radians(ROLL))
        self.right, self.up = c * self.right + s * self.up, -s * self.right + c * self.up


def laps():
    """The flow map of one lap: X[t, r] for starting radii r on the section, and the time and radius of return."""
    f = HERE / "lap.npz"
    if f.exists(): d = np.load(f); return d["r"], d["X"], d["T"], d["back"]
    a = np.radians(SECTION); r = np.linspace(1.6, 9.4, 521)
    X = chaos.flow("rossler", np.c_[r * np.cos(a), r * np.sin(a), 0.2 / (5.7 - r * np.cos(a))], 7.6, DT)
    th = np.unwrap(np.arctan2(X[..., 1], X[..., 0]), axis=0); th -= th[0]; t = np.arange(len(X)) * DT
    T = np.array([np.interp(2 * np.pi, th[:, i], t) for i in range(len(r))])
    back = np.array([np.interp(2 * np.pi, th[:, i], np.hypot(X[:, i, 0], X[:, i, 1])) for i in range(len(r))])
    np.savez_compressed(f, r=r, X=X.astype(np.float32), T=T, back=back); return r, X, T, back


def build():
    r, X, T, back = laps(); t = np.arange(len(X)) * DT
    f, Tr = CubicSpline(r, back), CubicSpline(r, T); at = [RectBivariateSpline(t, r, X[..., k], kx=3, ky=3) for k in range(3)]
    fine = np.linspace(r[0], r[-1], 20001); rc = fine[np.argmax(f(fine))]; top = float(f(rc)); low = float(f(top))
    star = brentq(lambda u: f(u) - u, rc, top)                       # the lap that closes on itself
    n1, n2 = round((star - low) / PITCH), round((top - star) / PITCH)
    S = np.r_[np.linspace(low, star, n1 + 1), np.linspace(star, top, n2 + 1)[1:]]
    bias = lambda u, s: 0.3 * np.where(u > rc, 1, -1) * ease(np.abs(u - rc) / 0.6) * ease((s / Tr(u) - 0.55) / 0.2)  # depth order only
    rng = np.random.default_rng(3); D = rng.uniform(1.3, 2.3, len(S))  # how long a line takes to part from / join its neighbour
    # where folded lines come back, each is led to the nearest starting line (less than half a pitch away)
    up = [i for i in range(len(S)) if S[i] > rc]; near = {i: int(np.argmin(np.abs(S - f(S[i])))) for i in up}; near[n1] = n1
    owner = {n1: n1}; rest = [i for i in up if i != n1]
    cost = np.abs(np.array([[f(S[i]) - S[j] for j in range(len(S))] for i in rest])); cost[:, n1] = 9; cost[cost > 1.2 * PITCH] = 9
    for a, j in zip(*linear_sum_assignment(cost ** 2)):
        if cost[a, j] < 9: near[rest[a]] = int(j); owner[int(j)] = rest[a]
    pos = {j: float(f(S[i])) for j, i in owner.items()}; keys = sorted(pos)

    def lap(j):
        s = np.arange(0, float(Tr(S[j])), DT / 2); s = np.r_[s, float(Tr(S[j]))]
        a = pos[j] if j in pos else pos[min(keys, key=lambda k: abs(pos[k] - S[j]))]
        u = a + (S[j] - a) * ease(s / D[j]); return u, s, (0.02 if j not in pos else -1.0) < np.abs(u - a)

    def join(i):                                                      # a folded line that shares its place: it merges and ends
        j = near[i]; s = np.arange(0, D[i], DT / 2); a = float(f(S[i])); u = a + (S[j] - a) * ease(s / D[i])
        v = pos[j] + (S[j] - pos[j]) * ease(s / D[j]); return u, s, np.abs(u - v) > 0.02
    chains, folds, starts = [], [], [j for j in range(len(S)) if j not in owner]
    for j in starts:
        parts = [lap(j)]; k = j; n = 0
        while k in near:
            n += 1
            if owner[near[k]] == k: k = near[k]; parts.append(lap(k))
            else: parts.append(join(k)); break
        chains.append(parts); folds.append(n)
    P3 = lambda u, s: np.stack([g.ev(s, u) for g in at], -1)
    curves = []
    for parts, n in zip(chains + [[lap(n1)]], folds + [9]):
        u, s, ok = (np.concatenate([p[k] for p in parts]) for k in range(3))
        if len(curves) == len(chains): m = int(0.45 * len(u)); u, s, ok = (np.roll(x[:-1], -m) for x in (u, s, ok))  # closed: no seam
        curves.append((n, P3(u, s), bias(u, s), ok))
    return curves, (at, Tr, bias, low, top, rc)


def depth(cam, info, res=2400):
    at, Tr, bias, low, top, rc = info; g = np.linspace(low, top, 500); q = np.linspace(0, 1, 1100)
    U, Q = np.meshgrid(g, q); s = Q * Tr(U); P = np.stack([a.ev(s, U) for a in at], -1)
    xy, d = cam.project(P.reshape(-1, 3)); d = (d - bias(U, s).ravel()); k = (res - 1) / (BOX[2] - BOX[0]); ny = int(res * 180 / 267)
    A = np.column_stack([(xy - BOX[:2]) * k, d]).reshape(U.shape + (3,)); Z = np.full((ny, res), np.inf)
    a, b, c, e = A[:-1, :-1], A[1:, :-1], A[:-1, 1:], A[1:, 1:]; m = 12
    for x in np.linspace(0, 1, m):
        for y in np.linspace(0, 1, m):
            G = ((1 - x) * (1 - y) * a + x * (1 - y) * b + (1 - x) * y * c + x * y * e).reshape(-1, 3)
            ix, iy = np.rint(G[:, 0]).astype(int), np.rint(G[:, 1]).astype(int); o = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < ny)
            np.minimum.at(Z, (iy[o], ix[o]), G[o, 2])
    h = int(round(HALO * k)); yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    return maximum_filter(Z, 3), minimum_filter(Z, footprint=xx * xx + yy * yy <= h * h), k


def shown(cam, c, b, ok, Zs, eps=0.12, far=2.0, gap=6):
    Z, Zh, k = Zs; xy, d = cam.project(c); d = d - b; ij = np.rint((xy - BOX[:2]) * k).astype(int)
    ins = ((ij >= 0) & (ij < Z.shape[::-1])).all(1); ix, iy = np.where(ins[:, None], ij, 0).T
    keep = ok & ins & (d <= Z[iy, ix] + eps) & (d <= Zh[iy, ix] + far)
    out = []
    for a, e in runs(keep):
        if out and a - out[-1][1] < gap and ok[out[-1][1]:a].all(): out[-1][1] = e
        else: out.append([a, e])
    return [xy[a:e] for a, e in out if length([xy[a:e]]) > 3.0 / MM]


def piece():
    cam = View(); curves, info = build(); Zs = depth(cam, info)
    pens = [("over the fold once at most", RED), ("twice in a row", BLUE), ("three times or more", BLACK)]; L = {c: [] for _, c in pens}
    pool = np.empty((0, 2))
    for n, *c in sorted(curves, key=lambda c: (-min(c[0], 3), -len(c[1]))):   # the long-lived lines first; a later line starts or stops where
        for q in shown(cam, *c, Zs):                                          # it can no longer be told apart from one already drawn
            q = densify(q, 0.03); keep = np.ones(len(q), bool) if not len(pool) else cKDTree(pool).query(q)[0] > MERGE
            new = [q[a:b] for a, b in runs(keep) if (b - a) * 0.03 * MM > 7.0]; L[pens[int(np.clip(n - 1, 0, 2))][1]] += new
            if new: pool = np.vstack([pool] + new)
    return {"layers": [(l, c, L[c]) for l, c in pens], "bounds": BOX}
