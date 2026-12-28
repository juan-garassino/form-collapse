"""The free system unwinding from the still point inside a lobe until control catches it on the loop LR. Saves catch.npz."""
import numpy as np, chaos
from pathlib import Path
from scipy.spatial import cKDTree
H = Path(__file__).resolve().parent; loop = np.load(H / "orbits.npz")["LR"]; tree = cKDTree(loop)
C = np.array([np.sqrt(72), np.sqrt(72), 27.0])
q = chaos.flow("lorenz", C + [0.02, 0, 0], 120, 0.002)[:, 0]
r = np.linalg.norm(q - C, axis=1); z = q[:, 2]
tops = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:])) + 1
sw = np.flatnonzero(q[:, 0] < 0)[0]; tops = tops[tops < sw]
print("turns before it would leave:", len(tops), "z tops", z[tops][-8:].round(2), "loop top", loop[:, 2].max().round(2))
from scipy.spatial import cKDTree as KD                  # judge each catch as it is drawn: one clean tangent landing
import sys; sys.path.insert(0, str(H)); import piece as P
orbits = np.load(H / "orbits.npz"); L = [P.place(P.fine(orbits[w]) * ([-1, -1, 1] if o else [1, 1, 1]), j) for j, (w, o) in enumerate(P.CHAIN)]
A = np.vstack(L); lo, hi = A.min(0), A.max(0); s = min(258 / (hi[0] - lo[0]), 174 / (hi[1] - lo[1])); lp = P.densify(L[0] * s, 0.05); T2 = KD(lp)
best = []
for n in range(1, 6):                                    # moment control is switched on, counted in turns before leaving
    for f in np.linspace(0, 1, 13)[:-1]:
        i = int(tops[-n] + f * ((tops[-n + 1] if n > 1 else sw) - tops[-n]))
        for gain in (0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0):
            p, u = chaos.held("lorenz", q[i], loop, 3.0, dt=0.002, gain=gain, limit=40)
            w = P.place(np.vstack([q[i - 700:i], p]), 0) * s; d = T2.query(w)[0]
            if not (d > 0.7).any() or d[-1] > 0.3: continue
            m = np.flatnonzero(d > 0.7)[-1]; cross = np.flatnonzero(d[:m] < 0.15); arc = np.hypot(*np.diff(w, axis=0).T)
            close = arc[:m][d[:m] < 0.8].sum()             # mm beside the loop before the landing
            v = (w[m + 1] - w[m]) / arc[m]; k = T2.query(w[m])[1]; t = lp[(k + 3) % len(lp)] - lp[k - 3]; t /= np.hypot(*t)
            ang = np.degrees(np.arccos(min(1, abs(v @ t))))
            g = np.gradient(w[600:m + 60], axis=0); h = np.unwrap(np.arctan2(g[:, 1], g[:, 0])); kink = np.abs(np.diff(np.gradient(h) / np.hypot(*g.T))).max()
            if p[:max(m - 700, 1), 0].min() > 0: best.append((close + 1.5 * ang + 0.1 * u.max() + 400 * kink, close, ang, u.max(), n, f, gain, i, m))
best.sort(); print(*[np.round(b, 2) for b in best[:6]], sep="\n")
_, _, _, _, n, f, gain, i, m = best[int(sys.argv[1]) if len(sys.argv) > 1 else 0]; p, u = chaos.held("lorenz", q[i], loop, 3.0, dt=0.002, gain=gain, limit=40)
np.savez(H / "catch.npz", path=np.vstack([q[tops[-26]:i], p]).astype(np.float32), still=C)
