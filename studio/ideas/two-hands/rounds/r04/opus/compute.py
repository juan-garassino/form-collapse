"""Slow part, saved to lines.npz (needs map.npz, the lap map from r02, and order.npz, the order of the laps found by drafts/cycle2.py).
free  N laps of the untouched Rossler flow, each integrated in full from its own point s_k. The places x_k are smoothly spaced; lap k ends near place p[k].
      Two small misses are taken out so that all laps join into ONE closed line with no corner. Start: the lap is drawn as the true path from x_k and
      passes over to the true path from s_k during the flight (a mix of two neighbouring true paths). Landing: a solution of the flat flow (z = 0) is
      added, growing over the last FADE time units. The size of what was added is printed.
held  the outermost lap, with the trained agent (rossler_hold, real force limit, observation and time step) switched on after `when` time units."""
from agents import *
HERE = Path(__file__).parent; dt = 0.0025
ease = lambda t: (lambda t: t * t * t * (10 - 15 * t + 6 * t * t))(np.clip(t, 0, 1))
FADE, PASS = 3.0, (1.6, 4.4)                                                 # time units (half a lap is about 3)
# the flat flow: dx = -y, dy = x + 0.2 y: how a small shift travels in the disc


def carry(shift, t):
    """A shift of the point on the section (along x), carried along the flat flow for the times t (negative = before)."""
    w = np.sqrt(1 - 0.01); e = np.exp(0.1 * t); return shift * np.column_stack([e * (np.cos(w * t) - 0.1 / w * np.sin(w * t)), e * np.sin(w * t) / w])


def free(order=HERE / "order.npz"):
    o = np.load(order); x, p, s = o["x"], o["p"], o["s"]; m = np.load(HERE / "map.npz"); n = len(x)
    point = lambda s: np.column_stack([-s, 0 * s, np.interp(s, m["r"], m["z"])]); f, g = (chaos.flow("rossler", point(v), 6.8, dt) for v in (s, x)); laps, k, bent = [], n - 1, []
    for _ in range(n):
        q = f[:, k]; i = np.flatnonzero((q[:-1, 1] > 0) & (q[1:, 1] <= 0) & (q[:-1, 0] < 0)); i = i[i > 800][0]
        c = q[i, 1] / (q[i, 1] - q[i + 1, 1]); T = (i + c) * dt; t = np.arange(i + 1) * dt; land = -(q[i] + c * (q[i + 1] - q[i]))[0]
        lap = q[:i + 1] + (g[:i + 1, k] - q[:i + 1]) * (1 - ease((t - PASS[0]) / (PASS[1] - PASS[0])))[:, None]
        lap[:, :2] += carry(land - x[p[k]], t - T) * (1 - ease((T - t) / FADE))[:, None]; bent.append(np.linalg.norm(lap - q[:i + 1], axis=1).max()); laps.append((lap, q[:i + 1].copy(), T)); k = p[k]
    print(n, "laps, closed:", k == n - 1, "| largest bend", max(bent), "mean", np.mean(bent), "| lap times", min(l[2] for l in laps), max(l[2] for l in laps))
    return laps                                                    # first the outermost lap, then in the order they are travelled


def check():
    """Independent number: one-loop unstable orbit of Rossler (a = b = 0.2, c = 5.7), known period 5.88108 (cycle table of ChaosBook, from memory)."""
    q, T = chaos.upo("rossler", np.array([-5.9, 0.0, 0.02]), 5.9); print("one-loop orbit period", T)
    from scipy.integrate import solve_ivp
    o = np.load(HERE / "order.npz"); m = np.load(HERE / "map.npz"); s = o["s"][-1]; p0 = [-s, 0, np.interp(s, m["r"], m["z"])]
    r = solve_ivp(lambda t, u: chaos.rate("rossler", u), (0, 5), p0, method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    print("outer lap at t = 5: our step against DOP853", np.abs(chaos.flow("rossler", p0, 5, dt)[-1, 0] - r).max())
    fp = min(chaos.fixed_points("rossler"), key=np.linalg.norm); c = (5.7 - np.sqrt(5.7**2 - 4 * 0.04)) / 2; print("still point", fp, "closed form", (c, -5 * c, 5 * c))


if __name__ == "__main__":
    check(); laps = free(); env, _ = env_model("rossler", "hold"); per = env.substeps * env.dt; print("control interval", per, "force", env.max_force)
    raw, T = laps[0][1], laps[0][2]; when = np.r_[np.arange(3.0, 4.01, 0.05)]; i = np.rint(when / dt).astype(int)
    h, u = run("rossler", "hold", raw[i], 200, 0, fine=8)
    out = {f"lap{k}": np.vstack([l[0][::2], ]).astype(np.float32) for k, l in enumerate(laps)}
    np.savez_compressed(HERE / "lines.npz", n=len(laps), when=when, took=per / (env.substeps * 4), held=h.transpose(1, 0, 2)[:, ::2].astype(np.float32), push=u.T[:, ::2].astype(np.float32), **out)
