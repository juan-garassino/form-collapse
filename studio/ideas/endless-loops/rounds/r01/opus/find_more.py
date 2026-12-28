"""Adds longer orbits to orbits.npz: Newton only on near-returns whose turn word is new."""
import numpy as np, chaos, find_orbits as f
F = dict(np.load(f.H / "orbits.npz")); mir = lambda w: min((u := w.translate(str.maketrans("LR", "RL")))[i:] + u[:i] for i in range(len(w)))
tried = {}
for g, T in chaos.near_returns("lorenz", t=700, longest=5.4, close=1.3, most=6000):
    w = f.word(chaos.flow("lorenz", g, T, T / 500)[:, 0])
    if not 4 <= len(w) <= 7 or w in F or mir(w) in F or tried.get(w, 0) > 5: continue
    if any(len(w) % k == 0 and w == w[:k] * (len(w) // k) for k in range(1, len(w))): continue
    tried[w] = tried.get(w, 0) + 1; r = chaos.upo("lorenz", g, T, n=1200, tries=14)
    if r is not None and f.word(r[0]) == w: F[w] = r[0]; print(w, round(r[1], 4), flush=True)
np.savez(f.H / "orbits.npz", **F); print(len(F))
