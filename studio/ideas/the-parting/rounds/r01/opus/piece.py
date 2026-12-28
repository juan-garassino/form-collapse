"""THE PARTING. Sixty starts closer together than a hair, unrolled in time; the sixty-first is held.

Across: time. Up the sheet: the running sum of Lorenz x, so a line climbs while its start circles the right wing
of the attractor and sinks while it circles the left one. A start that alternates wings for ever goes straight on:
that is the unstable orbit on which the red one is held."""
import os
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import isotonic_regression
from page import *
from field import *
from forms import *
import chaos

HERE = os.path.dirname(os.path.abspath(__file__))
P = dict(T=11.0, dt=0.0025, n=30, eps=3.2e-3, unit=2.02, gap=1.12, channel=2.0, sig=0.09, first=2.2, rate=0.906, wait=1.2, apart=1.5, open=0.45, off=0.25)


def starts(q=P):
    """The red one kept on its orbit and the sixty free ones: running sums of x, in mm up the sheet."""
    f = np.load(os.path.join(HERE, "orbit.npz")); orb = f["orb"]; dt = q["dt"]; n = q["n"]
    x0 = orb[np.argmin(np.abs(orb[:-1, 0]) + np.abs(orb[:-1, 1]))]           # between the wings
    s = np.r_[-np.arange(n, 0, -1), np.arange(1, n + 1)] * q["eps"]
    X = chaos.flow("lorenz", x0 + s[:, None] * np.array([1, 1, 0.]) / 2**.5, q["T"], dt)
    h, _ = chaos.held("lorenz", x0, orb, q["T"], dt)
    return np.arange(len(h)) * dt, np.cumsum(h[:, 0]) * dt * q["unit"], np.cumsum(X[:, :, 0], 0) * dt * q["unit"]


def births(S, r, t, q=P):
    """When each line leaves which neighbour. Outermost first, then always the middle of the widest gap. The k-th may
    show once the sheaf, growing as exp(rate t), has room for k lines; within the next half turn it takes the moment
    when its start and a line already drawn are closest and no other line is just leaving beside it."""
    m = S.shape[1]; first = []; todo = [(0, r), (r, m - 1)]
    while todo:
        a, b = todo.pop(0); c = (a + b) // 2
        if c not in (a, b): first.append(c); todo += [(a, c), (c, b)]
    first = [0, m - 1] + first; born = np.full(m, 1e9); born[r] = -1; parent = np.full(m, r)
    for k, j in enumerate(first):
        t0 = q["first"] + np.log(k + 1) / q["rate"]; w = np.flatnonzero((t >= t0) & (t <= t0 + q["wait"])); best = None
        lo = [u for u in range(j) if born[u] < t0]; hi = [u for u in range(j + 1, m) if born[u] < t0]
        for v in lo[-1:] + hi[:1]:
            d = np.abs(S[w, j] - S[w, v]) + 0.6 * (t[w] - t0); d += sum(q["apart"] * np.exp(-((t[w] - born[u]) / 0.2)**2) for u in range(max(0, j - 5), min(m, j + 6)) if 0 < born[u] < 1e8); i = np.argmin(d)
            if best is None or d[i] < best[0]: best = (d[i], t[w[i]], v)
        born[j], parent[j] = best[1:]
    return born, parent


def tracks(q=P):
    t, H, I = starts(q); below = (I < H[:, None]).sum(1); I = np.sort(I, 1); r = int(np.median(below[t > 5]))                       # where two free starts meet they touch and part
    S = np.insert(I, r, H, axis=1); m = S.shape[1]; born, parent = births(S, r, t, q)
    age = np.clip((t[:, None] - born) / q["open"], 0, 1); age = age * age * (3 - 2 * age)
    Y = np.repeat(H[:, None], m, 1); old_first = np.argsort(born, kind="stable")
    for i in range(len(t)):
        on = np.flatnonzero(born <= t[i]); y = S[i].copy(); a = age[i]
        for j in old_first[1:len(on)]: y[j] = y[parent[j]] + (y[j] - y[parent[j]]) * a[j]
        k = int(np.searchsorted(on, r)); g = np.full(len(on), q["gap"]); g[k:k + 2] = q["channel"]; g[0] = 0
        g[1:] *= np.minimum(a[on[1:]], a[on[:-1]]); w = np.ones(len(on)); w[k] = 1e6; c = np.cumsum(g)
        Y[i, on] = isotonic_regression(y[on] - c, weights=w).x + c           # room for the pen; the held line does not give way
    for j in old_first[1:]:
        i = np.searchsorted(t, born[j]); Y[:i, j] = Y[:i, parent[j]]         # before it leaves, a line lies on its neighbour
    return t, r, gaussian_filter1d(Y, q["sig"] / q["dt"], axis=0, mode="nearest"), born, parent


def piece(q=P):
    t, r, Y, born, parent = tracks(q); x = t / q["T"] * 267.0; Y += 90 - (Y.min() + Y.max()) / 2; free = []
    print("extent", np.ptp(Y), "held at", Y[:, r].mean())
    for j in range(Y.shape[1]):
        if j == r: continue
        i = np.searchsorted(t, born[j] - .2); i += np.argmax(np.abs(Y[i:, j] - Y[i:, parent[j]]) > q["off"])
        w = np.clip((x[i:] - x[i]) / 3.0, 0, 1); w = w * w * (3 - 2 * w)     # closes the last 0.25 mm onto the neighbour
        free.append(np.c_[x[i:], Y[i:, j] - (Y[i, j] - Y[i, parent[j]]) * (1 - w)][::4])
    return {"layers": [("free", BLACK, free), ("held", RED, [np.c_[x, Y[:, r]][::4]])], "bounds": (0, 0, 267, 180)}
