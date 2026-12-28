"""Two stirrers taking turns. Lengths are millimetres on the page.

One stirrer turns the fluid around itself by th / (1 + (r / core)^2): a vortex whose core is not singular. Circles about a stirrer are only
turned, so one turn is exact, has an exact inverse and keeps every area. One round = the first stirrer, then the second.
"""
import numpy as np
from scipy.optimize import fsolve


def turn(x, y, stirrer, way=1):
    (cx, cy), th, core = stirrer
    dx, dy = x - cx, y - cy; a = way * th / (1 + (dx * dx + dy * dy) / core ** 2); c, s = np.cos(a), np.sin(a)
    return cx + c * dx - s * dy, cy + s * dx + c * dy


def stir(x, y, stirrers, rounds=1):
    for _ in range(rounds):
        for s in stirrers: x, y = turn(x, y, s)
    return x, y


def unstir(x, y, stirrers, rounds=1):
    for _ in range(rounds):
        for s in stirrers[::-1]: x, y = turn(x, y, s, -1)
    return x, y


def jacobian(p, st, h=1e-4):
    f = lambda x, y: np.array(stir(x, y, st))
    return np.column_stack([(f(p[0] + h, p[1]) - f(p[0] - h, p[1])) / 2 / h, (f(p[0], p[1] + h) - f(p[0], p[1] - h)) / 2 / h])


def fixed_points(st, box=(-130, -90, 130, 90)):
    """Points that come back to their own place after one round: [(point, trace)]. |trace| < 2 is calm, > 2 tears."""
    out = []
    for x in np.linspace(box[0], box[2], 23):
        for y in np.linspace(box[1], box[3], 16):
            p, _, ok, _ = fsolve(lambda q: np.array(stir(q[0], q[1], st)) - q, (x, y), full_output=1)
            if ok == 1 and box[0] < p[0] < box[2] and box[1] < p[1] < box[3] and all(np.hypot(*(p - q)) > 1 for q, _ in out):
                out.append((p, float(np.trace(jacobian(p, st)))))
    return out


def calm_curve(p, r, st, direction, turns=4000, order=14, n=900):
    """The closed curve that a point r mm from the calm point p paints as it is stirred for ever: one round maps it onto itself.
    Returns (curve, scatter): scatter in mm is the misfit of the orbit to a smooth curve, large once the orbit is chaotic."""
    x, y = p[0] + r * np.cos(direction), p[1] + r * np.sin(direction); q = np.empty((turns, 2))
    for k in range(turns): q[k] = x, y; x, y = stir(x, y, st)
    d = q - p; L = np.linalg.cholesky(d.T @ d / turns); d = d @ np.linalg.inv(L).T; a = np.arctan2(d[:, 1], d[:, 0])   # as a near-circle
    base = lambda t: np.column_stack([np.ones_like(t)] + [f(k * t) for k in range(1, order + 1) for f in (np.cos, np.sin)])
    co, *_ = np.linalg.lstsq(base(a), np.hypot(*d.T), rcond=None); miss = np.abs(base(a) @ co - np.hypot(*d.T)).max() * np.sqrt(np.linalg.det(L))
    t = np.linspace(0, 2 * np.pi, n + 1); rr = base(t) @ co; c = np.column_stack([rr * np.cos(t), rr * np.sin(t)]) @ L.T + p; c[-1] = c[0]
    return c, float(miss)
