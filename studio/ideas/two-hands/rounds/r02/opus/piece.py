from page import *
import chaos
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).parent
LAPS, HANDS = 15, (1.6, 3.45)                         # laps of the closed free path; when the agent takes over on the last of them (time units)
STOPS = (0.12, 0.5)                                  # how far from the still point each held line stops, so that the pupil stays open
AZIM, ELEV, ROLL = 248.0, 63.0, -61.0
NEAR, LEAN, STEEP = 0.28, 16.0, 6.0                 # mm, mm, degrees: see weave()
STEP, SHORT, LEAST = 0.12, 4.0, 8.0
FORK, ROOM = 330.0, 0.6                             # mm: the first stretch of the free path, beside the held one


def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def tangent(p): g = np.gradient(p, axis=0); return g / np.maximum(np.hypot(*g.T), 1e-12)[:, None]


def paths():
    """The free path from the first takeover, through all its laps, to the start of the last lap; and the caught ones from there into the eye."""
    d = np.load(HERE / "lines.npz"); laps = [d[f"lap{LAPS}_{k}"].astype(float) for k in range(LAPS)]; last, dt = laps[-1], 0.005
    held = []
    for t, stop in zip(HANDS, STOPS):
        k = int(np.argmin(abs(d["when"] - t))); i = int(round(d["when"][k] / dt)); h = d["held"][k].astype(float)[::2]; dh = 2 * float(d["took"][0])
        w = ease((np.arange(len(h)) * dh + d["when"][k] - 4.6) / 0.8)[:, None]; h += w * (gaussian_filter1d(h, 0.13 / dh, axis=0) - h)     # the push jumps every 0.23
        e = np.flatnonzero(np.hypot(*(h[:, :2] - h[-1, :2]).T) > stop)[-1]; held.append(np.vstack([last[:i], h[:e]]))
    i = int(round(HANDS[0] / dt)); free = np.vstack([last[i:-1]] + [l[:-1] for l in laps[:-1]] + [last[:1]])
    return free, held


def sheet(p):
    v, _ = chaos.view(p, AZIM, ELEV); r = np.radians(ROLL)
    return v @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])


def fine(p, st=STEP):
    p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]]; d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return CubicSpline(d, p)(np.linspace(0, d[-1], max(int(d[-1] / st), 8)))


def weave(lines):
    """Lines in order of rank, never bent more than a pen's width. Where a lower line comes to lie on a higher one (closer than NEAR, nearly
    parallel) it is not drawn a second time: it glides the last NEAR mm onto that line over LEAN mm and leaves it again the same way."""
    P, T, tree, out, cos = np.empty((0, 2)), np.empty((0, 2)), None, [], np.cos(np.radians(STEEP))
    for q in lines:
        p = fine(q); t = tangent(p); own = np.arange(len(p)); on = np.zeros(len(p), bool)
        if tree is not None:
            for i, h in enumerate(tree.query_ball_point(p, NEAR)): on[i] = len(h) and np.abs(T[h] @ t[i]).max() > cos
        if tree is not None and len(out) == len(HANDS):           # the free path leaves the held one only where there is room for both pens
            i = np.arange(min(int(FORK / STEP), len(p))); on[i] |= tree.query(p[i])[0] < ROOM
        me = cKDTree(p)                                           # the free path is one long line: it also meets its own earlier laps
        for i, h in enumerate(me.query_ball_point(p, NEAR)):
            h = np.array(h); h = h[h < i - 400]; h = h[~on[h]] if len(h) else h
            if len(h) and np.abs(t[h] @ t[i]).max() > cos: on[i] = True
        for a, b in runs(on):
            if (b - a) * STEP < SHORT: on[a:b] = False
        for a, b in runs(~on):
            if (b - a) * STEP < LEAST and a > 0 and b < len(p): on[a:b] = True
        base = np.vstack([P, p[~on]]); btan = np.vstack([T, t[~on]]); index = np.r_[np.full(len(P), -10**6), own[~on]]; full = cKDTree(base); new = []
        for a, b in runs(~on):
            c = p[a:b].copy()
            for back, cut in ((False, a > 0), (True, b < len(p))):
                if not cut: continue
                e = b - 1 if back else a; h = np.array(full.query_ball_point(p[e], 2 * ROOM)); h = h[(np.abs(index[h] - e) > 400) & (np.abs(btan[h] @ t[e]) > cos)]
                if len(out) == len(HANDS) and not new and not back: h = np.array(full.query_ball_point(p[e], 2 * ROOM)); h = h[index[h] < 0]     # it leaves the red
                if not len(h): continue
                shift = base[h[np.argmin(np.hypot(*(base[h] - p[e]).T))]] - p[e]; n = min(int(LEAN / STEP), len(c) // 2)
                w = (1 - ease(np.arange(n) / n))[:, None] * shift
                if back: c[-n:] += w[::-1]
                else: c[:n] += w
            new.append(c)
        out.append(new)
        for c in new: P, T = np.vstack([P, c]), np.vstack([T, tangent(c)])
        tree = cKDTree(P)
    return out


def piece():
    free, held = paths(); F, C = sheet(free), [sheet(h) for h in held]
    P = np.vstack([F] + C); lo, hi = P.min(0), P.max(0); s = max((hi[0] - lo[0]) / 267, (hi[1] - lo[1]) / 180); c = (lo + hi) / 2
    done = weave([(q - c) / s for q in C[::-1] + [F]]); n = len(C); flat = lambda g: [q for group in g for q in group]
    return {"layers": [("free", BLACK, flat(done[n:])), ("caught by the agent", RED, flat(done[:n]))], "bounds": (-133.8, -90.2, 133.8, 90.2)}
