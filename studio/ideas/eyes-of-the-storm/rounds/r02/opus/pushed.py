"""The simplest closed path of the Lorenz flow at heat 28 (once round each still point), followed as a small steady push on x
grows from nothing. Newton shooting on two nodes at z = 27, continued in small steps. Writes pushed.npz."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import fsolve
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[4] / "kit"))
import chaos

def push(a, b=0.0): chaos.SYSTEMS["lorenz"] = lambda x, y, z: (10 * (y - x) + a, x * (28 - z) - y + b, x * y - 8 / 3 * z)

def shoot(P, T, sub=300):
    """Nodes P (2, 3) on z = 27 and the times T between them, closed by Newton's method."""
    K = len(P); P, T = P.copy(), T.copy(); P[:, 2] = 27
    def ends(X):
        for _ in range(sub): X = chaos.step("lorenz", X, (T / sub)[:, None])
        return X
    for _ in range(25):
        B = ends(P); res = np.r_[(B - np.roll(P, -1, 0)).ravel(), P[:, 2] - 27]
        if not np.isfinite(res).all(): raise RuntimeError('lost')
        if np.abs(res).max() < 1e-8: return P, T
        A = np.zeros((4 * K, 4 * K)); f = chaos.rate("lorenz", B)
        for j in range(3):
            D = P.copy(); D[:, j] += 1e-6; d = (ends(D) - B) / 1e-6
            for k in range(K): A[3 * k:3 * k + 3, 3 * k + j] = d[k]
        for k in range(K):
            n = 3 * ((k + 1) % K); A[3 * k:3 * k + 3, n:n + 3] -= np.eye(3); A[3 * k:3 * k + 3, 3 * K + k] = f[k]; A[3 * K + k, 3 * k + 2] = 1
        d = np.linalg.solve(A, -res); s = min(1.0, 1.5 / np.abs(d[:3 * K]).max()); P += s * d[:3 * K].reshape(K, 3); T += s * d[3 * K:]
    raise RuntimeError("lost")

def family(direction, sizes):
    push(0); orb, T0 = next(o for p, T in chaos.near_returns("lorenz", t=200, shortest=1.4, longest=1.7, close=1.0) if (o := chaos.upo("lorenz", p, T)) and 1.5 < o[1] < 1.6)
    up = [k for k in range(len(orb) - 1) if orb[k, 2] < 27 <= orb[k + 1, 2]]
    up.sort(key=lambda k: orb[k, 0])                                                # node 0 always beside the still point at negative x
    n = len(orb) - 1; P, T = orb[up], np.array([(up[1] - up[0]) % n, (up[0] - up[1]) % n]) * T0 / n
    out, eyes = [], []; e = [np.array([-72 ** .5, -72 ** .5, 27]), np.array([72 ** .5, 72 ** .5, 27])]
    for s in sizes:
        push(*(s * np.array(direction)))
        try: P, T = shoot(P, T)
        except (RuntimeError, np.linalg.LinAlgError, FloatingPointError): print("lost at", s); break
        out.append(np.vstack([chaos.flow("lorenz", p, t, t / 400)[:400, 0] for p, t in zip(P, T)] + [P[:1]]))
        e = [fsolve(lambda q: chaos.rate("lorenz", q), q) for q in e]; eyes.append(e)
    return np.array(out), np.array(eyes)

if __name__ == "__main__":
    path, eyes = family((1, 0), np.arange(0, 36.1, 1.0))                             # beyond 36 the search is lost
    np.savez_compressed(HERE / "pushed.npz", path=path.astype("f4"), eyes=eyes); print(path.shape)
