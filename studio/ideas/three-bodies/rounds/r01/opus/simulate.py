"""One family of three-body starts u + s*d + s^2*e, integrated both ways in time until every star has left the page -> paths.npz"""
import sys; from pathlib import Path; HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
from sim import *

def family(u, d, e, S, T=9, tol=1e-11):
    flip = np.r_[np.ones(6), -np.ones(6)]; out, drift = [], 0.0
    for s in S:
        v = centred(u + s * d + s * s * e); a, b = run(v * flip, T, 5000, tol), run(v, T, 5000, tol)
        drift = max(drift, abs(energy(b[-1]) - energy(v)), abs(energy(a[-1]) - energy(v)))
        out.append(np.vstack([a[:0:-1, :6], b[:, :6]]))
    return np.array(out).reshape(len(S), -1, 3, 2), drift

if __name__ == "__main__":
    e = run(EIGHT, T8, 50); print("figure eight after one known period: off by", np.abs(e[-1] - e[0]).max())
    z = np.load(HERE / "start.npz"); A, drift = family(z["u"], z["d"], z["e"], z["S"]); print("largest energy drift", drift)
    np.savez_compressed(HERE / "paths.npz", A=A.astype("f4"))
