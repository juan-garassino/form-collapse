"""Invariant curves of the kicked rotor (standard map), computed once and saved as curves_<K>.npz.

p' = p - K sin x,  x' = x + p'.  Every seed lies on one of the four symmetry lines of the map. A seed is kept only if its orbit
is regular (weighted Birkhoff average converges) and if every m-th point of it lies on one smooth closed loop; the loop is
those points sorted by angle. Kinds: m = 0 is a ring (goes all the way round), m >= 1 is one island of a chain of m."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

TAU = 2 * np.pi
N = 24000


def orbits(K, x, p, n=N):
    X = np.empty((n, len(x))); P = X.copy()
    for i in range(n):
        X[i], P[i] = x, p; p = p - K * np.sin(x); x = x + p
    return X, P


def regular(X, P):
    n = len(X) // 2; t = np.arange(1, n) / n; w = np.exp(-1 / (t * (1 - t))); w /= w.sum()
    f = np.cos(X) + np.sin(P + 0.3)
    return np.abs(w @ f[1:n] - w @ f[n + 1:2 * n]) < 1e-6


def periodic(t, xy, n, gap):
    """Closed curve through samples xy at angles t; None if they do not lie on one smooth curve."""
    o = np.argsort(t); t, xy = t[o], xy[o]; keep = np.r_[True, np.diff(t) > 2e-4]; t, xy = t[keep], xy[keep]
    if len(t) < 40 or np.diff(np.r_[t, t[0] + TAU]).max() > gap: return None
    mid = (xy[:-2] + (xy[2:] - xy[:-2]) * ((t[1:-1] - t[:-2]) / (t[2:] - t[:-2]))[:, None]) - xy[1:-1]
    size = np.ptp(xy, axis=0).max()
    if np.quantile(np.hypot(*mid.T), 0.98) > 0.01 * size: return None
    while len(t) > 2500: t, xy = t[::2], xy[::2]
    s = CubicSpline(np.r_[t, t[0] + TAU], np.vstack([xy, xy[:1]]), bc_type="periodic"); return s(np.linspace(0, TAU, n))


def rounded(q):
    """The curve stretched along its own axes until it is as wide as it is long."""
    q = q - (q.min(0) + q.max(0)) / 2; v = np.linalg.svd(q - q.mean(0), full_matrices=False)[2]; q = q @ v.T
    return (q - (q.min(0) + q.max(0)) / 2) / (np.ptp(q, axis=0) + 1e-12)


def turning(q, k=160):
    """Total turning of a closed curve in whole turns (1 = convex): a frayed coast wriggles and turns more."""
    q = rounded(q); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.linspace(0, d[-1], k)
    v = np.diff(np.column_stack([np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1])]), axis=0); a = np.arctan2(v[:, 1], v[:, 0])
    return np.abs((np.diff(np.r_[a, a[0]]) + np.pi) % TAU - np.pi).sum() / TAU


def loops(x, p, most=40):
    """All closed loops of one regular orbit: (m, [curves])."""
    if np.ptp(x - x[0]) > 3 * TAU or np.ptp(x) > TAU:                 # it travels: maybe a ring
        q = np.mod(x, TAU); c = periodic(q, np.column_stack([np.cos(q), p]), 1600, 0.12)
        if c is not None and np.ptp(p) < 2.6 and np.abs(np.diff(c[:, 1], 2)).max() < 4e-4:
            u = np.linspace(0, TAU, 1600); return 0, [np.column_stack([u, c[:, 1]])]
    w = p - TAU * 0
    for m in range(1, most + 1):
        a, b = x[::m], w[::m]
        drift = np.round((a - a[0]) / TAU) * TAU; a = a - drift
        if np.ptp(a) > 5.2 or np.ptp(b) > 5.2: continue
        out = []
        for j in range(m):
            a, b = x[j::m], w[j::m]; a = a - np.round((a - a[0]) / TAU) * TAU
            xy = np.column_stack([a, b]); g = rounded(xy); t = np.mod(np.arctan2(g[:, 1], g[:, 0]), TAU)
            q = periodic(t, xy, 1400, 0.35 if m == 1 else 0.15)
            if q is None or turning(q) > (1.1 if m == 1 else 1.02): break
            out.append(q)
        else: return m, out
    return None, []


def compute(K, seeds=900):
    p = (np.arange(seeds) + 0.5) / seeds * TAU
    x = np.r_[np.zeros(seeds), np.full(seeds, np.pi), p / 2, p / 2 + np.pi]; p = np.tile(p, 4)
    curves, kind, orbit = [], [], []
    for a in range(0, len(x), 300):
        X, P = orbits(K, x[a:a + 300], p[a:a + 300])
        for i in np.flatnonzero(regular(X, P)):
            m, cs = loops(X[:, i], P[:, i])
            for c in cs: curves.append(c if len(c) == 1600 else np.vstack([c, np.full((200, 2), np.nan)])); kind.append(m); orbit.append(a + i)
        print(a, len(curves), flush=True)
    return np.array(curves, np.float32), np.array(kind), np.array(orbit)


if __name__ == "__main__":
    K = float(sys.argv[1]); c, k, o = compute(K, int(sys.argv[2]) if len(sys.argv) > 2 else 900)
    np.savez_compressed(Path(__file__).parent / f"curves_{K}.npz", curves=c, kind=k, orbit=o)
    print({int(m): len(set(o[k == m])) for m in sorted(set(k))})
