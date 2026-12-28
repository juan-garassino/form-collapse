"""Slow part, saved to lines.npz: one lap of the free Rossler flow from a strip of starting points, and the trained agent's catch."""
from agents import *
STRIP = np.arange(-2.66, -9.05, -0.25)                        # free lines: where each one crosses the half plane y = 0, x < 0
CAUGHT = np.array([-9.17, -9.26, -9.365])                    # the outermost lines, which fly highest and land deepest
q = chaos.flow("rossler", chaos.settle("rossler"), 900, 0.01)[:, 0]
i = np.flatnonzero((q[:-1, 1] > 0) & (q[1:, 1] <= 0) & (q[:-1, 0] < 0)); sec = q[i][np.argsort(q[i][:, 0])]
xs = np.r_[STRIP, CAUGHT]; p0 = np.column_stack([xs, 0 * xs, np.interp(xs, sec[:, 0], sec[:, 2])])
f, _ = run("rossler", "hold", p0, 34, 10**6, fine=8); out = dict(strip=STRIP, caught=CAUGHT)
for k in range(len(xs)):
    x, y = f[:, k, 0], f[:, k, 1]; c = np.flatnonzero((y[:-1] > 0) & (y[1:] <= 0) & (x[:-1] < 0)); c = c[c > 200][0]
    s = y[c] / (y[c] - y[c + 1]); lap = np.vstack([f[:c + 1, k], f[c, k] + s * (f[c + 1, k] - f[c, k])]); out[f"lap{k}"] = lap
    if k >= len(STRIP):
        h, u = run("rossler", "hold", lap[-1], 420, 0, fine=8); out[f"held{k - len(STRIP)}"] = h[:, 0]; out[f"push{k - len(STRIP)}"] = u[:, 0]
np.savez_compressed(Path(__file__).parent / "lines.npz", **out)
