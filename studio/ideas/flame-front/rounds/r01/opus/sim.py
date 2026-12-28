"""Kuramoto-Sivashinsky: u_t = -u_xx - u_xxxx - u u_x + feedback, periodic x, spectral, ETDRK4 (Kassam and Trefethen).

run(...)      free chaos, then feedback -g(t) (u - target) toward an unstable cellular wave of the same equation
cell(width)   that wave: the steady one-cell solution (Newton); u + c is then an exact solution travelling at speed c
python sim.py check | python sim.py       checks against published numbers | writes front.npz
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent


def cell(width, m=48):
    """Odd steady solution sum b_j sin(2 pi j x / width) of KS; returns b."""
    q = 2 * np.pi / width
    j = np.arange(1, m + 1)
    lin = (q * j) ** 2 - (q * j) ** 4

    def res(b):   # -(u^2)_x / 2 projected on sin(j q x)
        x = np.arange(4 * m) / (4 * m) * width
        S = np.sin(q * np.outer(x, j)); C = np.cos(q * np.outer(x, j))
        return lin * b - (S @ b * (C @ (q * j * b))) @ S * 2 / len(x)
    b = np.zeros(m); b[0], b[1] = 2.0, -0.3
    for _ in range(60):
        r = res(b)
        J = np.array([(res(b + 1e-6 * e) - r) / 1e-6 for e in np.eye(m)]).T
        d = np.linalg.solve(J, -r); b = b + d * min(1, 1.0 / np.abs(d).max())
        if np.abs(d).max() < 1e-12:
            break
    return b


def wave(b, width, x):
    j = np.arange(1, len(b) + 1)
    return np.sin(2 * np.pi / width * np.multiply.outer(x, j)) @ b


def stepper(L, N, dt):
    k = 2 * np.pi / L * np.arange(N // 2 + 1)
    A = k ** 2 - k ** 4
    r = np.exp(1j * np.pi * (np.arange(1, 33) - .5) / 32)
    z = dt * A[:, None] + r
    E, E2 = np.exp(dt * A), np.exp(dt * A / 2)
    Q = dt * ((np.exp(z / 2) - 1) / z).mean(1).real
    f1 = dt * ((-4 - z + np.exp(z) * (4 - 3 * z + z ** 2)) / z ** 3).mean(1).real
    f2 = dt * ((2 + z + np.exp(z) * (z - 2)) / z ** 3).mean(1).real
    f3 = dt * ((-4 - 3 * z - z ** 2 + np.exp(z) * (4 - z)) / z ** 3).mean(1).real
    keep = k < 2 / 3 * k.max()

    def nl(v, push):
        u = np.fft.irfft(v, N)
        n = -0.5j * k * np.fft.rfft(u * u) * keep
        return n if push is None else n + np.fft.rfft(push(u))

    def step(v, push=None):
        a0 = nl(v, push); a = E2 * v + Q * a0
        a1 = nl(a, push); b = E2 * v + Q * a1
        b1 = nl(b, push); c = E2 * a + Q * (2 * b1 - a0)
        c1 = nl(c, push)
        return E * v + a0 * f1 + 2 * (a1 + b1) * f2 + c1 * f3
    return step


def seed(L, N, s):
    x = np.arange(N) / N * L
    g = np.random.default_rng(s)
    return x, sum(g.normal() * np.sin(2 * np.pi * m * x / L + g.uniform(0, 6.3)) for m in range(1, 16)) * .3


def run(L, cells, T, gain, amp, c, seed_no=1, N=256, dt=0.05, settle=150.0, every=4):
    """gain(t), amp(t), c: feedback strength, share of the wave kept, speed. t in [0, T]. Returns x, t, u, push size."""
    x, u = seed(L, N, seed_no)
    st = stepper(L, N, dt); v = np.fft.rfft(u); v[0] = 0
    for _ in range(int(settle / dt)):
        v = st(v)
    b = cell(L / cells)
    # the wave is offered at the phase nearest the front at the moment the hold begins
    ts, us, ps, phase = [], [], [], None
    for i in range(int(T / dt) + 1):
        t = i * dt; g = gain(t); push = None; p = 0 * x
        if g > 0:
            u = np.fft.irfft(v, N)
            if phase is None:
                sh = np.linspace(0, L / cells, 64, endpoint=False)
                phase = sh[np.argmin([((u - wave(b, L / cells, x - s)) ** 2).sum() for s in sh])]; t0 = t
            target = amp(t) * wave(b, L / cells, x - phase - c * (t - t0)) + c
            push = lambda w, g=g, target=target: -g * (w - target)
            p = push(u)
        if i % every == 0:
            ts.append(t); us.append(np.fft.irfft(v, N)); ps.append(p)
        v = st(v, push)
    return x, np.array(ts), np.array(us), np.array(ps)


def check():
    w = 22 / 3; b = cell(w)
    print("3-cell steady state, L=22: energy <u^2>/2 = %.4f (Cvitanovic, Davidchack, Siminos 2010, E3: 1.5876)" % (b @ b / 4))
    L, N, dt = 22.0, 64, 0.1
    x, u = seed(L, N, 3); st = stepper(L, N, dt); v = np.fft.rfft(u); v[0] = 0
    for _ in range(3000): v = st(v)
    d = 1e-7; w = v + np.fft.rfft(d * np.sin(2 * np.pi * x / L)); s = 0; n = 12000
    en = 0
    for i in range(n):
        for _ in range(10): v = st(v); w = st(w)
        e = np.linalg.norm(np.fft.irfft(w - v, N)); e0 = d * np.sqrt(N / 2)
        s += np.log(e / e0); w = v + (w - v) * e0 / e
    print("largest Lyapunov exponent, L=22: %.4f (published 0.048)" % (s / n))


# --- the print -------------------------------------------------------------------------------------------------
CELLS, WIDTH, T, C = 8, 8.9, 156.0, 0.44    # cells round the ring, width of one, length of the run, speed of the held wave
R0, R1 = 12.0, 205.0                        # mm on the page: last moment (inside the empty eye) and first moment
R_HOLD, R_FULL, R_CALM, R_FLAT = 92.0, 66.0, 64.0, 14.0   # feedback starts, is full, asks for a smaller wave, for none


def when(r):
    """Time drawn at page radius r (mm): inwards is later; logarithmic, evener far out and slower near the eye, by hand."""
    f = lambda r: 24 * np.log(r) + 0.2 * r - 450 / r
    return T * (f(R1) - f(r)) / (f(R1) - f(R0))


def ramp(t, a, b):
    s = np.clip((t - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def front(seed_no=4, gain=0.3):
    return run(CELLS * WIDTH, CELLS, T, lambda t: gain * ramp(t, when(R_HOLD), when(R_FULL)) + 0.7 * ramp(t, when(R_CALM), when(30)),
               lambda t: 1 - ramp(t, when(R_CALM), when(R_FLAT)), C, seed_no)


if __name__ == "__main__":
    if "check" in sys.argv:
        check()
    else:
        x, t, u, p = front()
        np.savez_compressed(HERE / "front.npz", x=x, t=t, u=u.astype("f4"), push=p.astype("f4"))
        rms = lambda a: np.sqrt((a ** 2).mean(1))
        for r in (150, 85, 75, 66, 56, 40, 25):
            i = np.argmin(abs(t - when(r))); print(r, "t %.0f  rms u %.2f  rms push %.3f" % (t[i], rms(u)[i], rms(p)[i]))
