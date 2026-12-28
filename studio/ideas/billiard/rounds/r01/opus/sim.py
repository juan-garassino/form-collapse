"""Exact billiards: a ball in an ellipse, optionally with round stones; reflections computed in closed form.
Table: x^2/A^2 + y^2/B^2 = 1. Run directly to print the checks and write paths.npz."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipkinc, ellipk


def bounce(p, v, A, B, stones=()):
    """Next hit of a ball at p moving along unit v: (point, new direction, index of the stone or -1 for the wall)."""
    M = np.array([1 / A**2, 1 / B**2])
    a, b, c = (M * v * v).sum(), (M * p * v).sum(), (M * p * p).sum() - 1
    t, who = (-b + np.sqrt(max(b * b - a * c, 0))) / a, -1
    for i, (cx, cy, r) in enumerate(stones):
        d = p - (cx, cy)
        bb, cc = d @ v, d @ d - r * r
        disc = bb * bb - cc
        if disc > 0 and 1e-9 < -bb - np.sqrt(disc) < t:
            t, who = -bb - np.sqrt(disc), i
    q = p + t * v
    n = M * q if who < 0 else q - np.array(stones[who][:2])
    n = n / np.linalg.norm(n)
    return q, v - 2 * (v @ n) * n, who


def run(p, v, n, A, B, stones=()):
    pts, who = [np.array(p, float)], [-1]
    v = np.array(v, float) / np.linalg.norm(v)
    for _ in range(n):
        q, v, w = bounce(pts[-1], v, A, B, stones)
        pts.append(q); who.append(w)
    return np.array(pts), np.array(who)


def tangent_shot(th, lam, A, B):
    """Point at angle th on the wall and the counter-clockwise direction that grazes the confocal ellipse (A^2-lam, B^2-lam)."""
    p = np.array([A * np.cos(th), B * np.sin(th)])
    a2, b2 = A * A - lam, B * B - lam
    # line p + t v is tangent to the caustic: a2 n_x^2 + b2 n_y^2 = (n.p)^2 with n normal to v
    f = lambda g: a2 * np.sin(g)**2 + b2 * np.cos(g)**2 - (-np.sin(g) * p[0] + np.cos(g) * p[1])**2
    t0 = np.arctan2(B * np.cos(th), -A * np.sin(th))      # wall tangent, counter-clockwise
    c0 = np.arctan2(-p[1], -p[0])
    c0 = t0 + (c0 - t0) % (2 * np.pi)
    g = brentq(f, t0, c0, xtol=1e-15)
    return p, np.array([np.cos(g), np.sin(g)])


def turns(lam, q, A, B, th=0.3):
    p, v = tangent_shot(th, lam, A, B)
    P, _ = run(p, v, q, A, B)
    return np.unwrap(np.arctan2(P[:, 1] / B, P[:, 0] / A))[[0, -1]] @ [-1, 1] / (2 * np.pi)


def closed(num, q, A, B, th=0.3):
    """Poncelet polygon: closes after q bounces and num turns. Returns (points q+1, lam)."""
    lam = brentq(lambda l: turns(l, q, A, B, th) - num, 1e-3 * B * B, B * B * 0.99999, xtol=1e-11)
    return run(*tangent_shot(th, lam, A, B), q, A, B)[0], lam


def rho(lam, A, B):
    """Turns per bounce in an ellipse from elliptic integrals: known closed form, no ball simulated."""
    m = (A * A - B * B) / (A * A - lam)
    return ellipkinc(np.arcsin(np.sqrt(lam) / B), m) / (2 * ellipk(m))


# ---------------------------------------------------------------- the table of this sheet (mm)
A, B = 129.0, 85.0
STONE = (46.0, 8.0, 25.0)
TURNS, BOUNCES = 13, 61        # the orderly ball
AIM, BALLS, EDGE = 30.0, 41, 72.0   # the beam: direction, number of neighbours, how close to grazing the outer ones are


def beam():
    """Parallel neighbours from the wall to the stone, then on to the wall. Array (BALLS, 3, 2)."""
    u = np.array([np.cos(np.radians(AIM)), np.sin(np.radians(AIM))]); side = np.array([-u[1], u[0]])
    s = np.linspace(-1, 1, BALLS + 1)[:-1] + 1 / (BALLS + 1)
    e = np.radians(EDGE)
    off = STONE[2] * np.sin(e) * s
    out = []
    for d in off:
        near = np.array(STONE[:2]) + side * d
        start = bounce(near, -u, A, B)[0]
        P, w = run(start, u, 2, A, B, [STONE])
        assert list(w) == [-1, 0, -1], w
        out.append(P)
    return np.array(out)


if __name__ == "__main__":
    from pathlib import Path
    ring, lam = closed(TURNS, BOUNCES, A, B)
    fan = beam()
    gap = np.abs(np.hypot(*np.diff(ring, axis=0).T)).min()
    print("orderly ball: turns per bounce, simulated", TURNS / BOUNCES, "elliptic integrals", rho(lam, A, B))
    print("closing error mm", np.linalg.norm(ring[0] - ring[-1]), "shortest chord", gap)
    # worst change of the conserved quantity (product of angular momenta about the two foci) over 2000 bounces
    c = np.sqrt(A * A - B * B)
    P, _ = run(*tangent_shot(.3, lam, A, B), 2000, A, B); v = np.diff(P, axis=0); v /= np.hypot(*v.T)[:, None]
    L = lambda f: (P[:-1, 0] - f) * v[:, 1] - P[:-1, 1] * v[:, 0]
    k = L(c) * L(-c); print("conserved product", k.mean(), "expected B^2-lam", B * B - lam, "spread", np.ptp(k))
    t = np.unwrap(np.arctan2(*(fan[:, 2] - fan[:, 1]).T[::-1])); print("beam 0 deg wide, after the stone", np.degrees(np.ptp(t)), "deg")
    np.savez(Path(__file__).with_name("paths.npz"), ring=ring, fan=fan, lam=lam, table=(A, B))
