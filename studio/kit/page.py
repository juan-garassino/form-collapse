"""Studio kit: page finishing. ``finish(...)`` fits world polylines to A4 landscape, clips to the margin, writes SVG + PNG."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

W, H, MARGIN = 297.0, 210.0, 15.0
BLACK, RED, BLUE = "#111111", "#c8102e", "#1f4fb4"

def runs(mask):
    idx = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(int), 0]))
    return list(zip(idx[::2], idx[1::2]))

def split(xy, keep=None):
    """Cut a curve at NaNs / where keep is False."""
    ok = np.isfinite(xy).all(1)
    if keep is not None: ok &= keep
    return [xy[a:b] for a, b in runs(ok) if b - a > 1]

def densify(p, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] <= step: return p
    t = np.r_[np.arange(0, d[-1], step), d[-1]]
    return np.column_stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])])

def length(strokes):
    return float(sum(np.hypot(*np.diff(q, axis=0).T).sum() for q in strokes))

def finish(name, layers, out, bounds=None, spacing=0.0, retrace=3.0, minlen=1.0, step=0.25, dpi=230, lw=0.62):
    """layers: list of (label, colour, [world polylines]). Fits to A4 landscape, lifts the pen
    on long runs that sit within `spacing` mm of earlier strokes, writes SVG + PNG preview."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    allp = np.vstack([q for layer in layers for q in layer[2]])
    lo, hi = (allp.min(0), allp.max(0)) if bounds is None else (np.array(bounds[:2]), np.array(bounds[2:]))
    s = min((W - 2 * MARGIN) / (hi[0] - lo[0]), (H - 2 * MARGIN) / (hi[1] - lo[1]))
    off = np.array([W / 2 - s * (lo[0] + hi[0]) / 2, H / 2 + s * (lo[1] + hi[1]) / 2])
    mm = lambda p: np.column_stack([off[0] + s * p[:, 0], off[1] - s * p[:, 1]])
    done, inked, lifted = [], [], 0.0
    for layer in layers:
        label, colour, strokes = layer[:3]; sp = layer[3] if len(layer) > 3 else spacing
        res = []
        for q in strokes:
            p = densify(mm(np.asarray(q, float)), step)
            keep = (p[:, 0] >= MARGIN) & (p[:, 0] <= W - MARGIN) & (p[:, 1] >= MARGIN) & (p[:, 1] <= H - MARGIN)
            if sp and inked:
                close = cKDTree(np.vstack(inked)).query(p, distance_upper_bound=sp)[0] < sp
                for a, b in runs(close):
                    if (b - a) * step > retrace: keep[a:b] = False; lifted += (b - a) * step
            for a, b in runs(keep):
                if (b - a) * step >= minlen:
                    seg = p[a:b]; res.append(np.vstack([seg[:-1:2], seg[-1:]]))
            if keep.any(): inked.append(p[keep])
        done.append((label, colour, res))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W}mm" height="{H}mm" viewBox="0 0 {W} {H}">']
    fig, ax = plt.subplots(figsize=(W / 25.4, H / 25.4), facecolor="white")
    for n, (label, colour, res) in enumerate(done, 1):
        svg.append(f'<g inkscape:groupmode="layer" inkscape:label="{n} {label}" fill="none" stroke="{colour}" stroke-width="0.3" stroke-linecap="round" stroke-linejoin="round">')
        svg += ['<polyline points="' + " ".join(f"{x:.2f},{y:.2f}" for x, y in q) + '"/>' for q in res]
        svg.append("</g>")
        for q in res: ax.plot(q[:, 0], q[:, 1], color=colour, lw=lw, solid_capstyle="round")
    svg.append("</svg>"); (out / f"{name}.svg").write_text("\n".join(svg))
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(out / f"{name}.png", dpi=dpi); plt.close(fig)
    pts = np.vstack([q for _, _, r in done for q in r])
    info = dict(name=name, scale_mm_per_unit=round(s, 2), strokes={l: len(r) for l, _, r in done},
                ink_mm={l: round(length(r)) for l, _, r in done}, lifted_mm=round(lifted),
                on_page=bool((pts.min(0) >= MARGIN - 0.01).all() and pts[:, 0].max() <= W - MARGIN + 0.01 and pts[:, 1].max() <= H - MARGIN + 0.01))
    print(info, flush=True); return info
