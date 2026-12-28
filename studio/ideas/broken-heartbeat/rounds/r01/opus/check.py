"""Two checks of sim.py. (1) Plane wave: frequency against the closed form w = c R^2 + b k^2 with R^2 = 1 - (1 + K) k^2.
(2) Free medium: growth rate of a small difference (positive = chaos); the same with the push on everywhere."""
import numpy as np
from sim import lap, run, sheet, noise, vortex
b, c, dx, dt = -.5, 1.5, .6, .012
if __name__ == "__main__":
    # (1) the no-flux walls allow a wave only in the middle, so run it periodic, one row, same scheme
    n = 200
    for K in (0., 4.):
        k = 2 * np.pi * 4 / (n * dx); x = np.arange(n) * dx; D = 1 + K + 1j * b
        A = .8 * np.exp(1j * k * x)
        def st(A):
            return A + dt * ((1 + 1j * c) * (1 - abs(A)**2) * A + D * (np.roll(A, 1) + np.roll(A, -1) - 2 * A) / dx**2)
        for _ in range(4000): A = st(A)
        p = np.angle(A[0]); w = 0
        for _ in range(500): A = st(A); q = np.angle(A[0]); w -= (q - p + np.pi) % (2 * np.pi) - np.pi; p = q
        R2 = 1 - D.real * k * k
        print(f"plane wave K={K}: amplitude {abs(A[0]):.5f} / exact {R2**.5:.5f}; frequency {c + w/(500*dt):.5f} / exact {c*R2 + b*k*k:.5f}")
    X, Y = sheet(60., dx)
    for K in (0., 4.):
        n1 = noise(X, 2, 2.5); A = run(n1 / np.sqrt(1 + abs(n1)**2), K, b, c, 100, dx, dt)
        e = 1e-3; B = A + e * noise(X, 9, 2.5); d0 = np.linalg.norm(B - A); s = []
        for j in range(24):
            A = run(A, K, b, c, 10, dx, dt); B = run(B, K, b, c, 10, dx, dt)
            d = np.linalg.norm(B - A); s.append(np.log(d / d0) / 10); B = A + (B - A) * d0 / d
        print(f"K={K}: growth rate of a small difference {np.mean(s[4:]):+.4f} per unit time, +- {np.std(s[4:])/20**.5:.4f}; defects left {(abs(A)<.25).sum()} cells")
