"""Find unstable periodic orbits of Lorenz, one per turn sequence (L/R word); saves orbits.npz."""
import sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[5] / "studio" / "kit"))
import chaos
def word(q):
    z = q[:-1, 2]; m = (z > np.roll(z, 1)) & (z >= np.roll(z, -1)) & (z > 27)
    w = "".join("R" if x > 0 else "L" for x in q[:-1][m, 0]); return min(w[i:] + w[:i] for i in range(len(w))) if w else ""
if __name__ == "__main__":
    found = {}
    for longest, close, t in ((1.8, 1.2, 250), (3.2, 1.0, 400), (4.8, 0.9, 600)):
        for g, T in chaos.near_returns("lorenz", t=t, longest=longest, close=close, most=130):
            r = chaos.upo("lorenz", g, T, n=900, tries=14)
            if r is None: continue
            q, T = r; w = word(q)
            if not w or any(len(w) % k == 0 and w == w[:k] * (len(w) // k) for k in range(1, len(w))) or w in found: continue
            found[w] = q; print(w, round(T, 4), flush=True)
    np.savez(H / "orbits.npz", **found)
