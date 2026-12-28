"""Slow part, saved to lines.npz.
free  N laps of ONE closed untouched path of the Rossler system (an unstable periodic orbit), found from its left/right sequence on the lap map
      (map.npz comes from r02; drafts/orbits.py picked the sequence whose laps share the disc out most evenly); every lap is integrated in full.
held  its outermost lap again, with the trained agent (rossler_hold, real force limit, observation and time step) switched on after `when` time units."""
from agents import *
HERE = Path(__file__).parent; dt = 0.0025
WANT = {10: [2.71, 4.97, 8.59, 3.68, 6.68, 8.33, 4.31, 7.69, 6.0, 9.07]}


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
    when = np.array([1.5, 1.8, 2.1, 2.4, 3.0, 3.1, 3.2, 3.3, 3.4, 3.45, 3.6, 3.7, 3.75, 3.8])
    for N in WANT:
        last = orbit(WANT[N])[1][-1]; i = np.rint(when / dt).astype(int)
        h, u = run("rossler", "hold", last[i], 130, 0, fine=8)
        out[f"held"] = h.transpose(1, 0, 2)[:, ::2].astype(np.float32)
    np.savez_compressed(HERE / "lines.npz", when=when, took=np.array([per / (env.substeps * 4)]), **out)
