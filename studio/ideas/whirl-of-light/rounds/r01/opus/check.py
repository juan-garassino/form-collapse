"""Checks of the ring: exponents of the Ikeda map, the still point, and the drawn lines taken back to straight rows."""
import sys; from pathlib import Path; H = Path(__file__).parent; sys.path[:0] = [str(H), str(H.parents[5] / "studio/kit")]
import numpy as np
from ring import *
import piece as pc
z = 0.1 + 0.1j; S = np.zeros(2); Q = np.eye(2); n = 200000
for k in range(n + 100):
    Q, R = np.linalg.qr(jac(z) @ Q); z = trip(z)
    if k >= 100: S += np.log(np.abs(np.diag(R)))
S /= n; print("exponents", S, "sum", S.sum(), "ln U^2", np.log(U * U), "dimension", 1 + S[0] / -S[1])
h = 1e-6; z = 0.3 - 0.7j; num = np.array([(trip(z + h) - trip(z - h)) / 2 / h, (trip(z + 1j * h) - trip(z - 1j * h)) / 2 / h])
print("jacobian against differences", np.abs(np.array([num.real, num.imag]) - jac(z)).max())
z0 = still(); w, a = loose(z0); print("still point", z0, "rest", abs(trip(z0) - z0), "eigenvalues", w)
way = np.exp(1j * (a[0] + np.radians(pc.TILT))); worst = 0
for lab, col, rows in pc.piece()["layers"]:
    for q in rows:
        v = (q[:, 0] + 1j * q[:, 1]) / pc.SCALE + pc.AT; v = v[np.abs(v - pc.AT) < 3.4]
        for _ in range(pc.TRIPS): v = back(v)
        o = ((v - z0) / way).imag; worst = max(worst, np.ptp(o)) if len(o) else worst
print("rows straight again after going back, worst error", worst)
