"""Wave chaos in an oscillating medium, and one push that calms it.

    A_t = A + (1 + ib) lap A - (1 + ic) |A|^2 A  +  K(x) lap A

The complex Ginzburg-Landau equation. With b = -0.5 and c = 1.5 its spirals break up without end (check.py measures it).
The last term is the control, added inside the simulation: every cell is pushed toward the mean of its neighbours (lap A is exactly
that difference), with a gain K(x) that is zero in the free part of the sheet. In a medium beating in step the push vanishes.
"""
import numpy as np


def lap(A, dx):
    P = np.pad(A, 1, mode="edge")                       # no flux through the walls
    return (4 * (P[1:-1, :-2] + P[1:-1, 2:] + P[:-2, 1:-1] + P[2:, 1:-1])
            + P[:-2, :-2] + P[:-2, 2:] + P[2:, :-2] + P[2:, 2:] - 20 * A) / (6 * dx * dx)


def run(A, K, b, c, t, dx, dt):
    A = A.astype(np.complex64)
    D, g = np.asarray(1 + 1j * b + K, np.complex64), np.complex64(1 + 1j * c)
    for _ in range(int(round(t / dt))):             # watched from a frame turning at the rate c: small steps stay exact
        A = A + np.float32(dt) * (g * (1 - A.real**2 - A.imag**2) * A + D * lap(A, dx))
    return A


def sheet(W=180.0, dx=0.6):
    x = np.arange(0, W + dx / 2, dx)
    y = np.arange(0, W * 180 / 267 + dx / 2, dx)
    return np.meshgrid(x, y)


def noise(X, seed, size=4.0, dx=0.6):
    from scipy.ndimage import gaussian_filter
    r = np.random.default_rng(seed)
    n = gaussian_filter(r.normal(size=X.shape), size / dx) + 1j * gaussian_filter(r.normal(size=X.shape), size / dx)
    return n / np.abs(n).std()


def vortex(X, Y, x0, y0, sign=1):
    z = (X - x0) + 1j * sign * (Y - y0)
    return z / np.sqrt(np.abs(z) ** 2 + 4)


B, C, GAIN, WIDTH, DX, DT, SEED = -.5, 1.5, 4.0, 144.0, .6, .012, 11


def push_zone(X, Y, x0=94.0, y0=45.0, r=50.0, soft=5.0):
    """1 inside the held disc, 0 in the free tissue, smooth between."""
    return 1 / (1 + np.exp(np.clip((np.hypot(X - x0, Y - y0) - r) / soft, -60, 60)))


def start(X, Y, m, seed=SEED):
    """Random beat everywhere, one single whirl where the push will act (placed by hand)."""
    n = noise(X, seed, 2.5)
    return n / np.sqrt(1 + np.abs(n) ** 2) * (1 - m) + m * vortex(X, Y, 94.0, 45.0)


if __name__ == "__main__":
    from pathlib import Path
    X, Y = sheet(WIDTH, DX)
    m = push_zone(X, Y)
    A, frames, times = start(X, Y, m), [], list(range(80, 211, 10))
    for a, t in zip([0] + times, times):
        A = run(A, GAIN * m, B, C, t - a, DX, DT)
        frames.append(A)
    np.savez_compressed(Path(__file__).parent / "drafts" / "frames.npz", A=np.array(frames), t=times, X=X, Y=Y, m=m)
    k = times.index(160)                          # the instant that is drawn
    np.savez_compressed(Path(__file__).parent / "beat.npz", A=frames[k], X=X, Y=Y, m=m, t=times[k])
