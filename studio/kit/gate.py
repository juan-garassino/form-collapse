"""Fabrication gate (no LLM): measures a plate SVG for paper safety. usage: gate.py SVG [SVG...]
Reports per plate: on page, pens, strokes (pen lifts), ink and travel length, crowding, hotspots."""
import sys, re, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

W, H, MARGIN, STEP = 297.0, 210.0, 15.0, 0.25
SPACING, RUN, CELL = 0.45, 3.0, 5.0         # mm: lines closer than this for long runs are stacked ink; hotspot cell
# Dense tone is allowed (hatching down to about 0.5 mm); stacked ink is not.
LIMITS = dict(crowded_share=0.03, hotspot_mm=55.0, strokes=1500, pens=3)

def read(svg):
    text = Path(svg).read_text(); layers = []
    for g in re.finditer(r'<g [^>]*inkscape:label="([^"]*)"[^>]*stroke="([^"]*)"[^>]*>(.*?)</g>', text, re.S):
        strokes = [np.array([tuple(map(float, p.split(","))) for p in m.split()]) for m in re.findall(r'points="([^"]*)"', g.group(3))]
        layers.append((g.group(1), g.group(2), strokes))
    return layers

def densify(p):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.r_[np.arange(0, d[-1], STEP), d[-1]]
    return np.column_stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]), t

def crash_ends(strokes, reach=1.5, touch=0.3, angle=25.0):
    """Line ends that run into another line at an angle (the "trimmed" look). Each open end is prolonged by
    ``reach`` mm; it crashes if it meets another stroke there at more than ``angle`` degrees. Tangent merges,
    closed loops and free ends do not count. Returns (crashing end points, number of open ends)."""
    pts, tan, sid, arc, ends = [], [], [], [], []
    for i, q in enumerate(strokes):
        p, t = densify(q)
        if len(p) < 6: continue
        g = np.gradient(p, axis=0); g = g / np.maximum(np.hypot(*g.T), 1e-9)[:, None]
        pts.append(p); tan.append(g); sid.append(np.full(len(p), i)); arc.append(t)
        if np.hypot(*(p[0] - p[-1])) > 0.6:
            k = min(4, len(p) - 1)
            for e, back, s in ((p[0], p[k], 0.0), (p[-1], p[-1 - k], t[-1])): ends.append((e, e - back, i, s))
    if not ends: return np.empty((0, 2)), 0
    P, T, I, A = np.vstack(pts), np.vstack(tan), np.concatenate(sid), np.concatenate(arc)
    tree = cKDTree(P); bad = []
    for e, d, i, s in ends:
        d = d / max(np.hypot(*d), 1e-9)
        ray = e + np.arange(0, reach + STEP, STEP)[:, None] * d
        for hits in tree.query_ball_point(ray, touch):
            h = np.array([k for k in hits if I[k] != i or abs(A[k] - s) > 3 * reach], int)
            if len(h):
                if np.degrees(np.arccos(np.clip(np.abs(T[h] @ d).max(), 0, 1))) > angle: bad.append(e)
                break
    return np.array(bad).reshape(-1, 2), len(ends)

def gate(svg, limits=None):
    limits = {**LIMITS, **(limits or {})}
    layers = read(svg); strokes = [q for _, _, st in layers for q in st if len(q) > 1]
    pts, sid, arc = [], [], []
    for i, q in enumerate(strokes):
        p, t = densify(q); pts.append(p); sid.append(np.full(len(p), i)); arc.append(t)
    P, I, A = np.vstack(pts), np.concatenate(sid), np.concatenate(arc)
    tree = cKDTree(P); crowded = np.zeros(len(P), bool)
    pairs = tree.query_pairs(SPACING, output_type="ndarray")
    far = (I[pairs[:, 0]] != I[pairs[:, 1]]) | (np.abs(A[pairs[:, 0]] - A[pairs[:, 1]]) > 4 * SPACING)
    crowded[pairs[far].ravel()] = True
    long_mm, start = 0.0, 0                     # crossings make short runs; only long runs side by side count
    for i in range(len(strokes)):
        c = crowded[start:start + len(pts[i])]; start += len(pts[i])
        idx = np.flatnonzero(np.diff(np.r_[0, c.astype(int), 0]))
        long_mm += sum((b - a) * STEP for a, b in zip(idx[::2], idx[1::2]) if (b - a) * STEP > RUN)
    ink = len(P) * STEP
    hist = np.histogram2d(P[:, 0], P[:, 1], bins=[np.arange(0, W + CELL, CELL), np.arange(0, H + CELL, CELL)])[0] * STEP
    hx, hy = np.unravel_index(hist.argmax(), hist.shape)
    travel = sum(np.hypot(*(strokes[i + 1][0] - strokes[i][-1])) for i in range(len(strokes) - 1))
    used = hist > 0
    r = dict(plate=Path(svg).stem, pens=len({c for _, c, st in layers if st}), strokes=len(strokes), ink_m=round(ink / 1000, 1), travel_m=round(travel / 1000, 1),
             on_page=bool(P[:, 0].min() >= MARGIN - 0.05 and P[:, 0].max() <= W - MARGIN + 0.05 and P[:, 1].min() >= MARGIN - 0.05 and P[:, 1].max() <= H - MARGIN + 0.05),
             page_used=round(float(used[3:-3, 3:-3].mean()), 2), crowded_mm=round(long_mm), crowded_share=round(long_mm / ink, 3),
             hotspot_mm=round(float(hist.max())), hotspot_at=(float(hx * CELL + CELL / 2), float(hy * CELL + CELL / 2)))
    bad, n_ends = crash_ends(strokes)               # reported, not part of the verdict: some joins are meant
    r["crash_ends"], r["open_ends"] = len(bad), n_ends
    if len(bad):
        cells, count = np.unique((bad // 20).astype(int), axis=0, return_counts=True); top = np.argsort(-count)[:5]
        r["crash_at"] = [(float(cells[k][0] * 20 + 10), float(cells[k][1] * 20 + 10), int(count[k])) for k in top]
    fails = [k for k in ("crowded_share", "hotspot_mm", "strokes", "pens") if r[k] > limits[k]] + ([] if r["on_page"] else ["on_page"])
    r["verdict"] = "PASS" if not fails else "FAIL: " + ", ".join(fails)
    return r

if __name__ == "__main__":
    rows = [gate(s) for s in sys.argv[1:]]
    for r in rows: print(json.dumps(r))
