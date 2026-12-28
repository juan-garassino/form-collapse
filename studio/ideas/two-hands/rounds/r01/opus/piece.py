from page import *
from field import *
from forms import *
import chaos
from pathlib import Path

HERE = Path(__file__).parent
AZIM, ELEV, ROLL = -145.0, 56.0, -72.0
PART, JOIN = np.radians(110), np.radians(110)


def angle(p):
    """Turning angle since the half plane y = 0, x < 0 (0 to 2 pi over one lap)."""
    a = np.unwrap(np.arctan2(p[:, 1], p[:, 0])); return a - a[0]


def ease(t): t = np.clip(t, 0, 1); return t * t * t * (10 - 15 * t + 6 * t * t)


def at(p, a, th): return np.column_stack([np.interp(th, a, p[:, i]) for i in range(3)])


def lines():
    d = np.load(HERE / "lines.npz"); strip, n = d["strip"], len(d["strip"]); m = len(d["caught"])
    laps = [d[f"lap{k}"] for k in range(n + m)]; ang = [angle(p) for p in laps]; land = np.array([p[-1, 0] for p in laps])
    held = [d[f"held{k}"] for k in range(m)]
    starts = np.r_[strip, d["caught"]]
    goal = np.array([int(np.argmin(abs(strip - x))) for x in land[:n]])            # each free landing joins the next lap's nearest line
    taken = sorted(set(goal)); pos = np.r_[starts[taken], land[n:]]; free = []
    for k in range(n):
        p, a = laps[k].copy(), ang[k]
        if k not in taken:                                                          # nobody lands here: the line parts from a neighbour
            j = int(np.argmin(abs(pos - starts[k]))); w = ease(a / PART)[:, None]
            other = at(laps[taken[j]], ang[taken[j]], a) if j < len(taken) else at(held[j - len(taken)], angle(held[j - len(taken)]), a)
            p = other + (p - other) * w
        w = ease((a - a[-1] + JOIN) / JOIN); p[:, :2] *= (1 + (starts[goal[k]] / land[k] - 1) * w)[:, None]
        free.append(p)
    caught = []
    for k in range(m):
        h = held[k]; e = np.flatnonzero(np.hypot(*(h[:, :2] - h[-1, :2]).T) > (0.55, 0.55, 0.12)[k])[-1]
        p, a = laps[n + k][:-1], ang[n + k][:-1]; o = at(laps[n - 1], ang[n - 1], a)
        caught.append(np.vstack([o + (p - o) * ease(a / PART)[:, None], h[:e]]))   # they part from the outermost free line
    return free, caught


def sheet(p):
    v, _ = chaos.view(p, AZIM, ELEV); r = np.radians(ROLL)
    return v @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])


REST, FINE = 0.2, 0.5                             # mm left between a joining line and its neighbour (the 0.3 mm pen closes it); gap for the red lines
STEEP, SHORT, LEAST = 20.0, 3.0, 40.0


def comb(lines, gaps, bend, steep, short, least):
    """field.merge for lines that also cross: a line gives way only where it runs beside an earlier one (closer than its gap, less than
    ``steep`` degrees apart, for longer than ``short``); it bends onto that neighbour over ``bend`` and ends there. Crossings stay whole."""
    st, kept, P, T, tree = 0.15, [], np.empty((0, 2)), np.empty((0, 2)), None
    tangent = lambda p: (lambda g: g / np.maximum(np.hypot(*g.T), 1e-12)[:, None])(np.gradient(p, axis=0))
    for q, gap in zip(lines, gaps):
        p = densify(q, st); t = tangent(p); free = np.ones(len(p), bool)
        if tree is not None:
            near = tree.query_ball_point(p, gap)
            free = np.array([not len(h) or np.abs(T[h] @ v).max() < np.cos(np.radians(steep)) for h, v in zip(near, t)])
            for a, b in runs(~free):
                if (b - a) * st < short: free[a:b] = True
            for a, b in runs(free):
                if (b - a) * st < least: free[a:b] = False
        new = []
        for a, b in runs(free):
            c = p[a:b].copy()
            for flip, cut in ((False, a > 0), (True, b < len(p))):
                if not cut: continue
                c = c[::-1] if flip else c; k = min(int(bend / st), len(c) // 2); v = tangent(c)[0]
                h = np.array(tree.query_ball_point(c[0], 1.8 * gap)); h = h[np.abs(T[h] @ v) > np.cos(np.radians(30))]
                if len(h):                                       # lean onto the neighbour, no kink
                    shift = P[h[np.argmin(np.hypot(*(P[h] - c[0]).T))]] - c[0]; shift *= max(1 - REST / np.hypot(*shift), 0)
                    c[:k] += shift * (1 - ease(np.linspace(0, 1, k)))[:, None]
                c = c[::-1] if flip else c
            new.append(c)
        kept.append(new)
        for c in new: P, T = np.vstack([P, c]), np.vstack([T, tangent(c)])
        if new: tree = cKDTree(P)
    return kept


GAP, BEND = 0.75, 24.0                              # mm on the sheet


def piece():
    free, caught = lines(); F, C = [sheet(p) for p in free], [sheet(p) for p in caught]
    P = np.vstack(F + C); lo, hi = P.min(0), P.max(0); s = max((hi[0] - lo[0]) / 267, (hi[1] - lo[1]) / 180); c = (lo + hi) / 2
    b = (c[0] - 133.5 * s, c[1] - 90 * s, c[0] + 133.5 * s, c[1] + 90 * s)
    mm = 1 / max((b[2] - b[0]) / 267, 1e-9); order = list(range(len(F) - 1, -1, -2)) + list(range(len(F) - 2, -1, -2))
    done = comb([q * mm for q in C] + [F[k] * mm for k in order], [FINE] * len(C) + [GAP] * len(F), BEND, STEEP, SHORT, LEAST); n = len(C)
    flat = lambda groups: [q / mm for g in groups for q in g]
    return {"layers": [("free", BLACK, flat(done[n:])), ("caught by the agent", RED, flat(done[:n]))], "bounds": b}
