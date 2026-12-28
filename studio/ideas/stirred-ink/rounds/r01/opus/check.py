"""Checks of the simulation against independent numbers. Run from the project root with studio/kit on the path."""
import sys; sys.path[:0] = [sys.path[0], "studio/kit"]
import numpy as np, sim, piece
from scipy.integrate import solve_ivp
S, n = piece.STIRRERS, piece.ROUNDS
area = lambda c: abs(np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1])) / 2
length = lambda c: np.hypot(*np.diff(c, axis=0).T).sum()
s = piece.build(); t = s["tear"]; R = piece.DROP
c = piece.ring(lambda a: sim.stir(t[0] + R * np.cos(a), t[1] + R * np.sin(a), S, n), n=400000, step=0.02)
print("ribbon area", area(c), "circle", np.pi * R * R, "| outline", length(c), "was", 2 * np.pi * R)
# the exact map against the equation of motion (each stirrer on for unit time), integrated numerically
def ode(p):
    for _ in range(n):
        for (cx, cy), th, core in S:
            f = lambda _, q: th / (1 + ((q[0] - cx) ** 2 + (q[1] - cy) ** 2) / core ** 2) * np.array([-(q[1] - cy), q[0] - cx])
            p = solve_ivp(f, (0, 1), p, rtol=1e-11, atol=1e-11).y[:, -1]
    return p
P = np.random.default_rng(1).uniform((-130, -88), (130, 88), (40, 2))
print("largest map - ODE, mm", max(np.hypot(*(ode(p) - np.array(sim.stir(*p, S, n)))) for p in P))
for p, tr in sim.fixed_points(S):
    J = sim.jacobian(p, S)
    if abs(tr) < 2:                                    # turning angle: from the trace, and counted on a long orbit
        q = [p + (0.05, 0)]
        for _ in range(3000): q.append(np.array(sim.stir(*q[-1], S)))
        a = np.unwrap(np.arctan2(*(np.array(q) - p).T[::-1])); turn = np.degrees(abs(a[-1] - a[0]) / 3000)
        print("calm", p.round(1), "degrees per round, trace:", np.degrees(np.arccos(tr / 2)), "orbit:", min(turn, 360 - turn))
    else: print("tear", p.round(1), "stretch per round", (tr + np.sqrt(tr * tr - 4)) / 2, "det", np.linalg.det(J))
