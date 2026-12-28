from page import *
import chaos
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).parent
HANDS, STOPS = (3.55, 3.35), (0.3, 0.42)              # when the agent takes over on the outermost lap (time units); how far from the still point each red line stops
AZIM, ELEV, ROLL = 180.0, 46.0, -71.0
HELD, FREE = (1.5, 70.0), (0.6, 45.0)                # mm: lines that start as one are drawn as one until this far apart; the length over which the later one slides off


def ease(t): t = np.clip(t, 0, 1); return t * t * t * (10 - 15 * t + 6 * t * t)


def paths():
    """The outermost lap into the eye, once for each takeover (red); and the closed free path from the start of that lap (black)."""
    d = np.load(HERE / "lines.npz"); laps = [d[f"lap{k}"].astype(float) for k in range(int(d["n"]))]; dt, dh, held = 0.005, float(d["took"]) * 2, []
    for t, stop in zip(HANDS, STOPS):
        k = int(np.argmin(abs(d["when"] - t))); h = d["held"][k].astype(float); i = int(round(d["when"][k] / dt))
        w = ease((np.arange(len(h)) * dh + d["when"][k] - 4.0) / 0.8)[:, None]; h += w * (gaussian_filter1d(h, 0.13 / dh, axis=0) - h)     # the push jumps every 0.23
        e = np.flatnonzero(np.hypot(*(h[:, :2] - [0.007, -0.035]).T) > stop)[-1]; held.append(np.vstack([laps[0][:i], h[:e]]))
    return held, np.vstack(laps + [laps[0][:1]])


def sheet(p):
    v, _ = chaos.view(p, AZIM, ELEV); r = np.radians(ROLL)
    return v @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])


def fine(p, st=0.12):
    p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-3]]; d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return CubicSpline(d, p)(np.linspace(0, d[-1], int(d[-1] / st)))


def part(q, base, room, lean, st=0.12):
    """q starts as the same line as those in base: leave out the shared stretch and let q slide off its neighbour where there is room."""
    B = np.vstack(base); d, j = cKDTree(B).query(q); i = int(np.argmax(d > room)); c = q[i:].copy(); n = int(lean / st)
    c[:n] += (1 - ease(np.arange(n) / n))[:, None] * (B[j[i]] - q[i]); return c


def piece():
    held, free = paths(); S = [sheet(p) for p in held + [free]]
    P = np.vstack(S); lo, hi = P.min(0), P.max(0); s = max((hi[0] - lo[0]) / 267, (hi[1] - lo[1]) / 180); S = [fine((q - (lo + hi) / 2) / s) for q in S]
    red = [S[0]]
    for q in S[1:-1]: red.append(part(q, red, *HELD))
    return {"layers": [("free", BLACK, [part(S[-1], red, *FREE)]), ("caught by the agent", RED, red)], "bounds": (-133.8, -90.2, 133.8, 90.2)}
