"""FATE MAP r04, the simulation. Every point of the page is a start on the upright plane through both eyes of the Lorenz system;
it runs for T and is scored by its distance from home. Run: .venv/bin/python <this file> [check]. Saves fate.npz."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parents[4] / "kit"))
import chaos

HOME = np.array([72 ** 0.5, 72 ** 0.5, 27.0])        # the held eye: a fixed point the free system always leaves
T, GAIN, REACH, DT = 1.5, 5.5, 4.8, 0.0025            # running time; strength of the push; how near home it acts; time step
SCALE, TILT, AT = 0.175, 42.0, (14.0, -7.0)         # system units per mm; turn of the window (degrees); where home sits on the page (mm)
N, PAD = 1180, 14.0                                  # grid columns; mm computed beyond the frame


def page():
    x, y = 133.5 + PAD, 90 + PAD; h = 2 * x / (N - 1); m = int(round(2 * y / h)) + 1
    return np.meshgrid(np.linspace(-x, x, N), (np.arange(m) - (m - 1) / 2) * h)


def start(X, Y):
    a = np.radians(TILT); x, y = X - AT[0], Y - AT[1]
    u = 12 + SCALE * (x * np.cos(a) - y * np.sin(a)); z = 27 + SCALE * (x * np.sin(a) + y * np.cos(a))
    return np.stack([u / 2 ** 0.5, u / 2 ** 0.5, z], -1)


def push(p, gain=GAIN):
    d = HOME - p; return gain * d * np.exp(-(d ** 2).sum(-1, keepdims=True) / REACH ** 2)


def end(p, t=T, gain=GAIN, dt=DT):
    for _ in range(int(round(t / dt))): p = chaos.step("lorenz", p, dt, push(p, gain))
    return p


def check():
    from scipy.integrate import solve_ivp
    rng = np.random.default_rng(1); p = start(rng.uniform(-133, 133, 300), rng.uniform(-90, 90, 300))
    f = lambda t, q: chaos.rate("lorenz", q) + push(q)
    ref = np.array([solve_ivp(f, (0, T), q, method="DOP853", rtol=1e-11, atol=1e-11).y[:, -1] for q in p])
    e = np.abs(np.linalg.norm(end(p) - HOME, axis=-1) - np.linalg.norm(ref - HOME, axis=-1))
    print("against DOP853, 300 page points: fate error median %.1e, largest %.1e" % (np.median(e), e.max()))
    # free system: a small ball of starts must shrink by exp(-(10 + 1 + 8/3) t), whatever the path
    h, t = 1e-4, 0.5; q = p[:50]; J = np.stack([(end(q + h * v, t, 0) - end(q - h * v, t, 0)) / (2 * h) for v in np.eye(3)], -1)
    r = np.log(np.linalg.det(J)) / t; print("volume rate, free: %.4f to %.4f, known -13.6667" % (r.min(), r.max()))
    # free system at home: departure rate of a small spiral; known from the cubic l^3 + (41/3) l^2 + (304/3) l + 1440 = 0
    l = max(np.roots([1, 41 / 3, 8 / 3 * 38, 2 * 8 / 3 * 10 * 27]).real); w = max(np.roots([1, 41 / 3, 8 / 3 * 38, 1440]).imag)
    P = 2 * np.pi / w; a = end(HOME + np.array([[1e-4, 0, 0]]), 2 * P, 0, P / 200) - HOME; b = end(HOME + a, 5 * P, 0, P / 200) - HOME
    print("leaving rate at home, free: %.5f, known %.5f" % (np.log(np.linalg.norm(b) / np.linalg.norm(a)) / (5 * P), l))


if __name__ == "__main__":
    if "check" in sys.argv: check()
    X, Y = page(); s = start(X, Y); F = np.linalg.norm(end(s) - HOME, axis=-1); c = (X[0, 1] - X[0, 0]) ** 2
    if "check" in sys.argv: print("page area ending within 0.12 of home: %.0f mm2, push off %.0f mm2" % ((F < .12).sum() * c, (np.linalg.norm(end(s, gain=0) - HOME, axis=-1) < .12).sum() * c))
    np.savez_compressed(HERE / "fate.npz", F=F.astype("f4"))
