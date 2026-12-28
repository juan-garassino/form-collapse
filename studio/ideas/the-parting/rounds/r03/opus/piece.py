"""THE PARTING, third round. A sheaf of starts closer together than a hair, unrolled in time; one of them is held.

Across: time. Up the sheet: the running sum of Lorenz x, so a line climbs while its start circles the right wing of the
attractor and sinks while it circles the left one. A start that alternates wings for ever goes straight on: that is the
unstable orbit on which the red one is held. The others give it a white corridor and flow past on both sides.
In the last 40 mm neighbours are led together by hand (CLOSE), so that 13 lines leave the sheet and red leaves alone."""
import os
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import isotonic_regression
from page import *
import chaos

HERE = os.path.dirname(os.path.abspath(__file__))
P = dict(T=11.0, alone=0.8, period=1.5587, dt=0.0025, every=4, up=29, down=27, eps_up=8.39e-3, eps_down=2.79e-3, unit=1.93,
         gap=1.05, soft=1.1, reach=2.6, channel=1.6, margin=4.6, follow=0.3, corridor=(4.6, 7.0),
         sig=0.09, first=2.2, rate=0.86, wait=1.2, apart=1.5, open=0.5, off=0.25, draw=34, calm=9.5, stretch=6.0,
         cut=(1, 3, 12, 16), patience=2.2, cell=4.0, ahead=0.9)
ease = lambda u: (lambda c: c * c * (3 - 2 * c))(np.clip(u, 0, 1))


def starts(q=P):
    """The red one kept on its orbit and the free ones: running sums of x, in mm up the sheet."""
    orb = np.load(os.path.join(HERE, "orbit.npz"))["orb"]; dt = q["dt"]
    x0 = orb[np.argmin(np.abs(orb[:-1, 0]) + np.abs(orb[:-1, 1]))]           # between the wings
    s = np.r_[-np.arange(q["down"], 0, -1) * q["eps_down"], np.arange(1, q["up"] + 1) * q["eps_up"]]
    X = chaos.flow("lorenz", x0 + s[:, None] * np.array([1, 1, 0.]) / 2**.5, q["T"], dt)
    h, push = chaos.held("lorenz", x0, orb, q["T"], dt); e = q["every"]
    up = lambda x: (np.cumsum(x, 0) * dt * q["unit"])[::e]
    return (np.arange(len(h)) * dt)[::e], up(h[:, 0]), up(X[:, :, 0])


def births(S, r, t, q=P, cut=()):
    """When each line leaves which neighbour: outermost first, then the middle of the widest gap. The k-th may show once
    the sheaf, growing as exp(rate t), has room for k lines; soon after, it takes the moment when it and a drawn
    neighbour are closest. Once the corridor is open nothing leaves the red line any more."""
    m = S.shape[1]; first = []; todo = [(0, r), (r, m - 1)]
    while todo:
        a, b = todo.pop(0); c = (a + b) // 2
        if c not in (a, b): first.append(c); todo += [(a, c), (c, b)]
    first = [0, m - 1] + first; born = np.full(m, 1e9); born[r] = -1; parent = np.full(m, r)
    dt = t[1] - t[0]; n = int(q["ahead"] / dt); ranks = {j: k for k, j in enumerate(first) if j not in cut}
    def moment(j, settled):
        """Best time and neighbour for line j. `settled`: every other line has its time, so only true neighbours at that time count."""
        t0 = q["first"] + np.log(ranks[j] + 1) / q["rate"]; low = bool(cut) and 0 < j < r; best = None
        w = np.flatnonzero((t >= t0) & (t <= t0 + (q["patience"] if low else q["wait"])))
        when = t[w] if settled else np.full(len(w), t0); others = [u for u in range(m) if u != j and born[u] < 1e8]
        lo = [u for u in others if u < j and born[u] < when[-1]]; hi = [u for u in others if u > j and born[u] < when[-1]]
        for v in (lo + hi if settled else lo[-1:] + hi[:1]):
            d = np.abs(S[w, j] - S[w, v]) + 0.6 * (t[w] - t0) + (50 * (t[w] > q["corridor"][0] - 0.3) if v == r else 0)
            between = [u for u in others if min(j, v) < u < max(j, v)]
            d = d + 1e4 * ((born[v] >= when) | np.any([born[u] < when + 0.02 for u in between] + [when < 0], axis=0))
            if low:                                                          # below red: wait until a white cell is about to open
                near = np.abs(S[:, j] - S[:, v]); near = np.r_[near, np.repeat(near[-1], n)]
                d = d + 2 * np.clip(q["cell"] - np.array([near[i:i + n].max() for i in w]), 0, None)
            for u in others:
                if abs(u - j) <= 5 and born[u] > 0: d = d + q["apart"] * np.exp(-((t[w] - born[u]) / 0.2)**2)
            i = np.argmin(d)
            if best is None or d[i] < best[0]: best = (d[i], t[w[i]], v)
        return best[1:]
    for j in ranks: born[j], parent[j] = moment(j, False)
    if cut:
        for _ in range(3):
            for j in ranks:
                if 0 < j < r: born[j], parent[j] = moment(j, True)
        for j in ranks:                                                      # below red a line may only leave the line right beside it
            if j >= r: continue
            i = np.searchsorted(t, born[j]); lo = [u for u in range(j) if born[u] < born[j]]; hi = [u for u in range(j + 1, m) if born[u] < born[j]]
            parent[j] = min(lo[-1:] + hi[:1], key=lambda v: abs(S[i, j] - S[i, v]) + (50 if v == r and born[j] > q["corridor"][0] - 0.3 else 0))
    return born, parent


def room(y, wall, g, mu, reach):
    """Heights nearest to y (increasing, all above `wall`) that keep more than g[j] from the one below. The room is given by
    a soft push that grows as two lines close in, so spacing swells and shrinks instead of repeating one distance."""
    n = len(y); c = np.cumsum(g); z = np.maximum(isotonic_regression(y - c).x, wall) + c + 0.02 * np.arange(1, n + 1)
    def cost(z):
        d = np.diff(z, prepend=wall) - g
        return np.inf if d.min() <= 0 else 0.5 * ((z - y)**2).sum() + (mu * (d / reach - np.log(d / reach) - 1) * (d < reach)).sum()
    f = cost(z)
    for _ in range(60):
        d = np.diff(z, prepend=wall) - g; on = d < reach
        p = np.where(on, mu * (1 / reach - 1 / d), 0); h = np.where(on, mu / d**2, 0)
        grad = z - y + p - np.r_[p[1:], 0]
        A = np.vstack([np.r_[0, -h[1:]], 1 + h + np.r_[h[1:], 0]]); s = 1.0
        dz = solveh_banded(A, -grad) if n > 1 else -grad / A[1]
        while s > 1e-6 and cost(z + s * dz) > f: s *= 0.5
        z = z + s * dz; f = cost(z)
        if np.abs(dz).max() < 1e-3: break
    return z


def thin(t, r, Y, count, q=P):
    """Leave out the lines that never border a white cell: again and again the one whose wider side is narrowest."""
    keep = list(range(Y.shape[1])); late = t > q["corridor"][1] - 1
    while len(keep) > count + 1:
        d = np.diff(Y[late][:, keep], axis=1); side = np.maximum(d[:, 1:], d[:, :-1]); side = np.minimum(side, 12).mean(0)
        side[keep.index(r) - 1] = 1e9; keep.pop(1 + int(np.argmin(side)))
    return keep


def tracks(q=P):
    t, H, I = starts(q); I = np.sort(I, 1)                                   # where two free starts meet they touch and part
    r = int(np.median((I < H[:, None]).sum(1)[t > 5])); S = np.insert(I, r, H, axis=1)
    if q["draw"] < S.shape[1] - 1:
        keep = thin(t, r, lay(t, S, r, q)[0], q["draw"], q); S = S[:, keep]; r = keep.index(r)
    Y, born, parent = lay(t, S, r, q, q["cut"])
    return t, r, Y, born, parent, S


def lay(t, S, r, q=P, cut=()):
    """Every line's height on the sheet: true height, plus the least give that leaves room for the pen and the corridor."""
    H = S[:, r]; m = S.shape[1]
    born, parent = births(S, r, t, q, cut); a = ease((t[:, None] - born) / q["open"])
    Y = np.repeat(H[:, None], m, 1); order = [j for j in np.argsort(born, kind="stable")[1:] if j not in cut]
    late = t > 1; crest, trough = H[late].max(), H[late].min(); e = ease((t - q["corridor"][0]) / np.subtract(*q["corridor"][::-1]))
    f = q["follow"]; top = f * H + (1 - f) * crest + q["margin"]; bot = f * H + (1 - f) * trough - q["margin"]
    for i in range(len(t)):
        y = S[i].copy()
        for j in order:
            if born[j] <= t[i]: y[j] = y[parent[j]] + (y[j] - y[parent[j]]) * a[i, j]
        for side in (1, -1):
            on = np.flatnonzero((born <= t[i]) & (side * (np.arange(m) - r) > 0))[::side]
            if not len(on): continue
            aa = a[i, on]; near = np.minimum(aa, np.r_[1, aa[:-1]]); near = np.maximum(near, 1e-3)
            g = q["gap"] * near; wide = np.maximum.accumulate(aa[::-1])[::-1]
            edge = top[i] if side > 0 else -bot[i]; c0 = q["channel"] * aa[0]
            wall = (1 - e[i]) * (side * H[i] + c0) + e[i] * (edge - g[0])
            g[0] = max(g[0] * e[i], 1e-3)
            Y[i, on] = side * room(side * y[on], wall, g, q["soft"] * near**2, q["reach"])
    for j in order:
        i = np.searchsorted(t, born[j]); Y[:i, j] = Y[:i, parent[j]]         # before it leaves, a line lies on its neighbour
    return gaussian_filter1d(Y, q["sig"] / (t[1] - t[0]), axis=0, mode="nearest"), born, parent


def clock(t, q=P):
    """Where each moment sits across the sheet: even at first, then every moment takes more and more room, so that at the right every line,
    whatever it is doing, eases towards level and the whole field leaves together."""
    c = q["calm"]; f = lambda t: q["alone"] + t + (q["stretch"] / 3) * np.clip(t - c, 0, None)**3 / (q["T"] - c)**2
    return f(t) / f(q["T"]) * 267.0


# The closing, by hand: line a and line b lie together from sheet x (mm) onwards; the second of each pair stops there.
CLOSE = [(30, 29, 247), (24, 23, 250), (8, 7, 250), (14, 13, 253), (31, 30, 254), (22, 21, 257), (26, 25, 259), (33, 32, 259), (11, 10, 261),
         (17, 15, 264), (9, 8, 264), (21, 20, 266), (5, 4, 269), (32, 31, 272), (13, 11, 274), (27, 26, 275), (23, 22, 276), (7, 6, 277)]


def close(x, Y):
    """Neighbours lean towards one another and merge tangentially, the partings mirrored. Returns where each merged line stops."""
    Y = Y.copy(); group = {j: [j] for j in range(Y.shape[1])}; stop = {}
    for a, b, xe in CLOSE:
        A, B = group[a], group[b]; d = Y[:, a] - Y[:, b]; xe -= 15; D = np.interp(xe, x, d); L = np.clip(11 + 4 * D, 14, 36)
        s = ease((x - xe + L) / L)[:, None]; w = len(B) / (len(A) + len(B))   # the lighter bundle moves more
        Y[:, A] -= w * d[:, None] * s; Y[:, B] += (1 - w) * d[:, None] * s
        A += B; stop[b] = (a, xe)
        for j in B: group[j] = A
    return Y, stop


def piece(q=P):
    t, r, Y, born, parent, _ = tracks(q); full = clock(t, q); shift = 90 - (Y.min() + Y.max()) / 2; Y, stop = close(full, Y + shift)
    free = []
    print("extent", round(np.ptp(Y), 1), "red at", round(Y[:, r].mean(), 1), "below/above", r, Y.shape[1] - r - 1)
    for j in range(Y.shape[1]):
        if j == r or j in q["cut"]: continue
        i = np.searchsorted(t, born[j] - .2); i += np.argmax(np.abs(Y[i:, j] - Y[i:, parent[j]]) > q["off"])
        w = ease((full[i:] - full[i]) / 3.0)                                 # closes the last 0.25 mm onto the neighbour
        p = np.c_[full[i:], Y[i:, j] - (Y[i, j] - Y[i, parent[j]]) * (1 - w)]
        if j in stop:                                                        # the same closing on the right, onto the line it joins
            a, xe = stop[j]; gap = Y[i:, j] - Y[i:, a]; n = np.flatnonzero((np.abs(gap) > 0.17) & (p[:, 0] < xe))[-1]
            p[:, 1] -= gap[n] * ease(1 - (p[n, 0] - p[:, 0]) / 6.0); p = p[:n + 1]
        free.append(p)
    p = q["period"]; k = np.searchsorted(t, p); n = np.searchsorted(t, q["alone"])          # one part-turn of the held line alone first
    red = np.r_[Y[k - n:k, r] - Y[k, r] + Y[0, r], Y[:, r]]; at = np.r_[clock(t[k - n:k] - t[k], q), full]
    return {"layers": [("free", BLACK, free), ("held", RED, [np.c_[at, red]])], "bounds": (0, 0, 267, 180)}
