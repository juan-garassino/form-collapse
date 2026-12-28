"""The simplest closed path of the Lorenz flow (once round each still point), followed as the heat r rises from 24.75, where the
still points begin to repel, to 46. Shooting on two nodes at z = r - 1, continued in small steps. Writes family.npz."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[4] / "kit"))
import chaos

def heat(r): chaos.SYSTEMS["lorenz"] = lambda x, y, z: (10 * (y - x), x * (r - z) - y, x * y - 8 / 3 * z)

def shoot(P, T, r, sub=300):
    """Nodes P (K, 3) on z = r - 1 and the times T between them, closed by Newton's method."""
    K = len(P); P, T = P.copy(), T.copy(); P[:, 2] = r - 1
    def ends(X):
        for _ in range(sub): X = chaos.step("lorenz", X, (T / sub)[:, None])
        return X
    for _ in range(40):
        B = ends(P); res = np.r_[(B - np.roll(P, -1, 0)).ravel(), P[:, 2] - (r - 1)]
        if np.abs(res).max() < 1e-9: return P, T
        A = np.zeros((4 * K, 4 * K)); f = chaos.rate("lorenz", B)
        for j in range(3):
            D = P.copy(); D[:, j] += 1e-6; d = (ends(D) - B) / 1e-6
            for k in range(K): A[3 * k:3 * k + 3, 3 * k + j] = d[k]
        for k in range(K):
            n = 3 * ((k + 1) % K); A[3 * k:3 * k + 3, n:n + 3] -= np.eye(3); A[3 * k:3 * k + 3, 3 * K + k] = f[k]; A[3 * K + k, 3 * k + 2] = 1
        d = np.linalg.solve(A, -res); s = min(1.0, 1.5 / np.abs(d[:3 * K]).max()); P += s * d[:3 * K].reshape(K, 3); T += s * d[3 * K:]
    raise RuntimeError(f"lost at r = {r}")

if __name__ == "__main__":
    heat(28.0); orb, T0 = next(o for p, T in chaos.near_returns("lorenz", t=200, shortest=1.4, longest=1.7, close=1.0) if (o := chaos.upo("lorenz", p, T)) and 1.5 < o[1] < 1.6)
    up = [k for k in range(len(orb) - 1) if orb[k, 2] < 27 <= orb[k + 1, 2]]                      # the two outward passages
    P0, t0 = orb[up], np.array([(up[1] - up[0]), len(orb) - 1 - (up[1] - up[0])]) * T0 / (len(orb) - 1)
    heats, runs = np.arange(24.75, 46.01, 0.25), {}
    for way in (heats[heats >= 28], heats[heats < 28][::-1]):
        P, T = P0, t0
        for r in way:
            heat(r); P, T = shoot(P, T, r)
            runs[r] = np.vstack([chaos.flow("lorenz", p, t, t / 400)[:400, 0] for p, t in zip(P, T)] + [P[:1]])
    np.savez_compressed(HERE / "family.npz", heat=heats, path=np.array([runs[r] for r in heats])); print(len(heats), "closed paths, largest gap", max(np.abs(np.diff(q, axis=0)).max() for q in runs.values()))
