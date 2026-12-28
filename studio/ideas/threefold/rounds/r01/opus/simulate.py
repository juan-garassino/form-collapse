"""The field of the sheet. Every point of the page is a starting point on a plane square to the (1,1,1) axis of the Thomas flow; it is
carried for a fixed time and we keep how far along the axis it ends (height). Writes field.npz. Prints the checks quoted in NOTES.md."""
import sys
from pathlib import Path
import numpy as np
from orbits import U, V, N, step
HERE = Path(__file__).resolve().parent
DAMP, LIFT, TIME, DT = 0.09, 2.0, float(sys.argv[1]) if len(sys.argv) > 1 else 4.5, 0.02
TALL, CENTRE, ROLL, COLS = 10.4, (-0.9, 0.35), 20.0, 1360     # page height in flow units, page centre from the axis, turn of the page


def carry(p, t=TIME, a=DAMP):
    n = int(round(t / DT))
    for _ in range(n): p = step("thomas", a, p, t / n)
    return p
def start(x, y):
    """Point of the starting plane for page coordinates measured from the axis."""
    r = np.radians(ROLL); u, v = np.cos(r) * x - np.sin(r) * y, np.sin(r) * x + np.cos(r) * y
    return u[..., None] * U + v[..., None] * V + LIFT * N


if __name__ == "__main__":
    w = TALL * 267 / 180; pad = 1.02
    X, Y = np.meshgrid(np.linspace(-w / 2, w / 2, COLS) * pad + CENTRE[0], np.linspace(-TALL / 2, TALL / 2, round(COLS * 180 / 267)) * pad + CENTRE[1])
    F = np.vstack([carry(start(X[i:i + 100], Y[i:i + 100])) @ N for i in range(0, len(X), 100)])
    np.savez_compressed(HERE / "field.npz", F=F.astype(np.float32), x=X[0], y=Y[:, 0], time=TIME)
    # checks
    from scipy.integrate import solve_ivp
    rng = np.random.default_rng(1); q = rng.uniform(-5, 5, (200, 2)); f = carry(start(*q.T)) @ N; c, s = -.5, 3 ** .5 / 2
    for k in (0,1): q = q @ np.array([[c, s], [-s, c]]); print("height after turning the start by", 120 * (k + 1), ": largest change", np.abs(carry(start(*q.T)) @ N - f).max())
    q30 = q @ np.array([[0, 1], [-1, 0]]); print("same after 90 degrees (should be large)", np.abs(carry(start(*q30.T)) @ N - f).max())
    p = start(*q[:20].T); h = 1e-5; J = np.stack([(carry(p + h * e) - carry(p - h * e)) / (2 * h) for e in np.eye(3)], -1)
    d = np.linalg.det(J); print("volume left", d.min(), d.max(), "Liouville exp(-3 a t) =", np.exp(-3 * DAMP * TIME))
    g = lambda t, y: [np.sin(y[1]) - DAMP * y[0], np.sin(y[2]) - DAMP * y[1], np.sin(y[0]) - DAMP * y[2]]
    print("against DOP853", max(np.abs(solve_ivp(g, (0, TIME), u, method="DOP853", rtol=1e-11, atol=1e-12).y[:, -1] - carry(u)).max() for u in p))
    # chaos at this damping: mean stretching rate of 200 starts (transient dropped)
    p = rng.uniform(-3, 3, (200, 3)); d0 = 1e-7
    for _ in range(4000): p = step("thomas", DAMP, p, .05)
    q = p + d0 / 3 ** .5; tot = 0
    for i in range(16000):
        p, q = step("thomas", DAMP, p, .05), step("thomas", DAMP, q, .05)
        if i % 20 == 19: r = np.linalg.norm(q - p, axis=1); tot = tot + np.log(r / d0); q = p + (q - p) * (d0 / r)[:, None]
    print("largest Lyapunov exponent, 10/50/90 % of starts", np.percentile(tot / 800, [10, 50, 90]))
