"""Periodic orbits with threefold symmetry: after a third of the period the flow brings a point to its own image turned by 120 degrees.
Newton on flow(x, T/3) = turn(x), with the damping `a` of the flow as a parameter, so each orbit can be followed as `a` changes."""
import numpy as np

U = np.array([1, -1, 0]) / 2 ** .5; V = np.array([1, 1, -2]) / 6 ** .5; N = np.ones(3) / 3 ** .5
def rate(kind, a, p):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    if kind == "thomas": return np.stack([np.sin(y) - a * x, np.sin(z) - a * y, np.sin(x) - a * z], -1)
    return np.stack([-a * x - 4 * y - 4 * z - y * y, -a * y - 4 * z - 4 * x - z * z, -a * z - 4 * x - 4 * y - x * x], -1)
def step(kind, a, p, h):
    k = rate(kind, a, p); l = rate(kind, a, p + h / 2 * k); m = rate(kind, a, p + h / 2 * l); n = rate(kind, a, p + h * m)
    return p + h / 6 * (k + 2 * l + 2 * m + n)
def path(kind, a, x, T, n):
    p = np.asarray(x, float); out = [p]
    for _ in range(n): p = step(kind, a, p, T / n); out.append(p)
    return np.array(out)
def third(kind, a, x, T, turn, n=300, tries=25):
    """Solve flow(x, T) = x rolled by `turn`. Returns (x, T) or None. T is a third of the period."""
    x = np.array(x, float); T0 = T; h = 1e-6
    for _ in range(tries):
        e = path(kind, a, np.vstack([x, x + h * np.eye(3)]), T, n)[-1]; r = e[0] - np.roll(x, turn)
        if np.linalg.norm(r) < 1e-9: return x, T
        A = np.zeros((4, 4)); A[:3, :3] = (e[1:] - e[0]).T / h - np.roll(np.eye(3), turn, axis=0); A[:3, 3] = rate(kind, a, e[0]); A[3, :3] = rate(kind, a, x)
        d = np.linalg.lstsq(A, np.r_[-r, 0], rcond=None)[0]; s = min(1, .5 / (np.linalg.norm(d[:3]) + 1e-12)); x = x + s * d[:3]; T += s * d[3]
        if not np.isfinite(x).all() or T < .3 * T0 or T > 2 * T0: return None
    return None
def flat(p): return np.stack([p @ U, p @ V], -1), p @ N
