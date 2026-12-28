"""Slow part, saved to lines.npz.
free  N laps of ONE closed untouched path of the Rossler system (an unstable periodic orbit), found from its left/right sequence on the lap map
      (drafts/upo.py made map.npz and picked the sequence whose laps share the disc out most evenly); every lap is integrated in full.
held  its outermost lap again, with the trained agent (rossler_hold, real force limit, observation and time step) switched on after `when` time units."""
from agents import *
HERE = Path(__file__).parent; dt = 0.0025
WANT = {18: [2.66, 4.87, 8.47, 3.96, 7.13, 7.4, 6.73, 8.24, 4.55, 8.04, 5.06, 8.68, 3.47, 6.31, 8.84, 3.13, 5.71, 9.1],
        15: [2.66, 4.87, 8.47, 3.95, 7.13, 7.41, 6.72, 8.25, 4.52, 8.0, 5.18, 8.8, 3.22, 5.87, 9.1]}


def orbit(want):
    m = np.load(HERE / "map.npz"); r, y, z = m["r"], m["y"], m["z"]; c = y.argmax(); w = np.array(want, float)
    for _ in range(4):
        for j in range(len(w) - 1, -1, -1):
            t = w[(j + 1) % len(w)]
            w[j] = np.interp(t, y[:c + 1], r[:c + 1]) if w[j] < r[c] else np.interp(t, y[c:][::-1], r[c:][::-1])
    p = np.column_stack([-w, 0 * w, np.interp(w, r, z)]); f = chaos.flow("rossler", p, 6.6, dt); laps = []
    for k in range(len(w)):
        q = f[:, k]; i = np.flatnonzero((q[:-1, 1] > 0) & (q[1:, 1] <= 0) & (q[:-1, 0] < 0)); i = i[i > 800][0]
        s = q[i, 1] / (q[i, 1] - q[i + 1, 1]); laps.append(np.vstack([q[:i + 1], q[i] + s * (q[i + 1] - q[i])]))
    print(len(w), "largest miss at a lap's end", max(abs(-laps[k][-1, 0] - w[(k + 1) % len(w)]) for k in range(len(w))))
    return w, laps


if __name__ == "__main__":
    out = {}
    for N, want in WANT.items():
        w, laps = orbit(want); out[f"x{N}"] = w
        for k, l in enumerate(laps): out[f"lap{N}_{k}"] = l[::2].astype(np.float32) if len(l) % 2 else np.vstack([l[::2], l[-1:]]).astype(np.float32)
    env, _ = env_model("rossler", "hold"); per = env.substeps * env.dt; print("control interval", per, "force", env.max_force)
    last = laps[-1]; when = np.arange(1.4, 4.4, 0.05); i = np.rint(when / dt).astype(int)
    h, u = run("rossler", "hold", last[i], 130, 0, fine=8)
    x = np.array([[-q for q in h[1:][(h[:-1, j, 1] > 0) & (h[1:, j, 1] <= 0) & (h[:-1, j, 0] < 0)][:, j, 0]][:12] + [0] * 12 for j in range(len(when))], dtype=object)
    for j, t in enumerate(when): print(round(t, 2), np.round(last[i[j]], 1), [round(float(v), 2) for v in x[j][:12]], "")
    np.savez_compressed(HERE / "lines.npz", when=when, held=h.transpose(1, 0, 2).astype(np.float32), took=np.array([per / (env.substeps * 8)]), **out)
