"""Studio kit: chaotic flows, their fixed points and periodic orbits, and control. Every line on a sheet comes from here.

flow(name, x0, t, dt)         trajectories of many starting points at once: array (steps + 1, N, 3)
fixed_points(name)            equilibria from the closed forms, checked against the flow
upo(name, guess, period)      an unstable periodic orbit (closed curve) by Newton's method on the flow map
held(name, x0, orbit, ...)    the same system kept on an orbit by a small push (proportional feedback), with the push at every step
lyapunov(name)                largest exponent, by renormalised separation
"""
import numpy as np

SYSTEMS = {
    "lorenz": lambda x, y, z: (10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z),
    "rossler": lambda x, y, z: (-y - z, x + 0.2 * y, 0.2 + z * (x - 5.7)),
    "chen": lambda x, y, z: (35 * (y - x), -7 * x - x * z + 28 * y, x * y - 3 * z),
    "halvorsen": lambda x, y, z: (-1.27 * x - 4 * y - 4 * z - y * y, -1.27 * y - 4 * z - 4 * x - z * z, -1.27 * z - 4 * x - 4 * y - x * x),
    "aizawa": lambda x, y, z: ((z - 0.7) * x - 3.5 * y, 3.5 * x + (z - 0.7) * y, 0.6 + 0.95 * z - z**3 / 3 - (x * x + y * y) * (1 + 0.25 * z) + 0.1 * z * x**3),
    "thomas": lambda x, y, z: (np.sin(y) - 0.208186 * x, np.sin(z) - 0.208186 * y, np.sin(x) - 0.208186 * z),
}


def rate(name, p):
    return np.stack(SYSTEMS[name](p[..., 0], p[..., 1], p[..., 2]), -1)


def step(name, p, dt, push=0.0):
    f = lambda q: rate(name, q) + push
    a = f(p); b = f(p + dt / 2 * a); c = f(p + dt / 2 * b); d = f(p + dt * c)
    return p + dt / 6 * (a + 2 * b + 2 * c + d)


def flow(name, x0, t, dt=0.005):
    p = np.atleast_2d(np.asarray(x0, float)); n = int(round(t / dt)); out = np.empty((n + 1,) + p.shape); out[0] = p
    for i in range(n): out[i + 1] = p = step(name, p, dt)
    return out


def settle(name, x0=(1.0, 1.0, 1.0), t=60.0, dt=0.005):
    """A point on the attractor."""
    return flow(name, x0, t, dt)[-1, 0]


def fixed_points(name):
    from scipy.optimize import fsolve
    rng = np.random.default_rng(0); found = []
    for g in np.vstack([rng.normal(0, 12, (150, 3)), np.eye(3), np.zeros((1, 3))]):
        q, _, ok, _ = fsolve(lambda u: rate(name, u), g, full_output=True)
        if ok == 1 and np.abs(rate(name, q)).max() < 1e-8 and all(np.linalg.norm(q - f) > 1e-4 for f in found): found.append(q)
    return np.array(sorted(found, key=lambda q: tuple(np.round(q, 6))))


def upo(name, guess, period, n=600, tries=60):
    """Closed orbit through a point near `guess`: Newton on (point, period) with a phase condition. Returns (curve (n+1, 3), period),
    or None. Longer orbits (period above about 3 Lorenz turns) need a close guess: take a near-return of a long trajectory."""
    x, T = np.array(guess, float), float(period); n0 = rate(name, x); x_ref = x.copy()
    end = lambda pts, T: flow(name, pts, T, T / n)[-1]
    for _ in range(tries):
        h = 1e-6; pts = np.vstack([x, x + h * np.eye(3)]); e = end(pts, T); r = e[0] - x
        if np.linalg.norm(r) < 1e-9: return flow(name, x, T, T / n)[:, 0], T
        J = (e[1:] - e[0]).T / h - np.eye(3); A = np.zeros((4, 4)); A[:3, :3] = J; A[:3, 3] = rate(name, e[0]); A[3, :3] = n0
        d = np.linalg.lstsq(A, np.r_[-r, -n0 @ (x - x_ref)], rcond=None)[0]; s = min(1.0, 2.0 / (np.linalg.norm(d[:3]) + 1e-12))
        x, T = x + s * d[:3], T + s * d[3]
        if not np.isfinite(x).all() or T <= 0 or T > 3 * period: return None
    return None


def near_returns(name, t=400.0, dt=0.005, shortest=0.4, longest=8.0, close=0.6, most=60):
    """Guesses for upo(): (point, period) where a long trajectory almost comes back to itself, best first."""
    from scipy.spatial import cKDTree
    q = flow(name, settle(name), t, dt)[:, 0]; tree = cKDTree(q); out = []
    for i in range(0, len(q) - int(longest / dt), 7):
        j = np.array([k for k in tree.query_ball_point(q[i], close) if shortest / dt < k - i < longest / dt])
        if len(j): k = j[np.argmin(np.linalg.norm(q[j] - q[i], axis=1))]; out.append((np.linalg.norm(q[k] - q[i]), q[i], (k - i) * dt))
    return [(p, T) for _, p, T in sorted(out, key=lambda o: o[0])[:most]]


def held(name, x0, orbit, t, dt=0.005, gain=8.0, limit=40.0, start=0.0):
    """Free until `start`, then pushed toward the nearest point of `orbit` (n x 3) with at most `limit`. Returns (path, size of the push)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(orbit); p = np.array(x0, float); n = int(round(t / dt)); path, size = [p], [0.0]
    for i in range(n):
        u = np.zeros(3)
        if i * dt >= start:
            u = gain * (orbit[tree.query(p)[1]] - p); m = np.linalg.norm(u); u = u * min(1.0, limit / (m + 1e-12))
        p = step(name, p, dt, u); path.append(p); size.append(float(np.linalg.norm(u)))
    return np.array(path), np.array(size)


def lyapunov(name, t=400.0, dt=0.005, d0=1e-8):
    p = np.vstack([settle(name)] * 2); p[1, 0] += d0; s = 0.0; n = int(t / dt)
    for i in range(n):
        p = step(name, p, dt)
        if i % 20 == 19: d = np.linalg.norm(p[1] - p[0]); s += np.log(d / d0); p[1] = p[0] + (p[1] - p[0]) * d0 / d
    return s / (n * dt)


def view(p, azim=0.0, elev=0.0):
    """Orthographic view of points (..., 3): returns (..., 2) on the sheet and the depth (larger is nearer)."""
    a, e = np.radians([azim, elev]); x, y, z = p[..., 0], p[..., 1], p[..., 2]
    u = -np.sin(a) * x + np.cos(a) * y; f = np.cos(a) * x + np.sin(a) * y
    return np.stack([u, np.cos(e) * z - np.sin(e) * f], -1), np.cos(e) * f + np.sin(e) * z
