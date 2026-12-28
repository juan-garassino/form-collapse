"""One continuous field: lines that adapt to the forms instead of being cut by them.

A plate made of separate pieces laid on top of each other leaves lines that stop dead against other lines.
Here every form belongs to ONE smooth function, and the drawing is its level lines, so lines part around a
body, squeeze past it and close up again. Two lines that come too close for the pen merge tangentially.
"""
import numpy as np
import contourpy
from matplotlib.path import Path
from scipy.ndimage import binary_erosion, gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


def grid(bounds, n=500):
    """X, Y arrays covering (x0, y0, x1, y1) with n columns and square cells."""
    x0, y0, x1, y1 = bounds
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, max(int(round(n * (y1 - y0) / (x1 - x0))), 2))
    return np.meshgrid(xs, ys)


def smooth(p, sigma):
    """Take the grid's stair-steps out of a line: Gaussian along its length (world units); ends stay put."""
    closed = np.hypot(*(p[0] - p[-1])) < 1e-9
    q = _dense(p, sigma / 3)
    if len(q) < 12:
        return p
    if closed:
        q = gaussian_filter1d(q[:-1], 3, axis=0, mode="wrap")
        return np.vstack([q, q[:1]])
    pad = 12
    ext = np.vstack([2 * q[0] - q[pad:0:-1], q, 2 * q[-1] - q[-2:-pad - 2:-1]]) if len(q) > pad + 1 else q
    return gaussian_filter1d(ext, 3, axis=0)[pad:-pad] if len(ext) > len(q) else q


def level_lines(F, X, Y, levels, minlen=0.0):
    """Level lines of F (closed loops, or open only at the grid border or where F is nan)."""
    cell = X[0, 1] - X[0, 0]
    gen = contourpy.contour_generator(X, Y, np.ma.masked_invalid(F))
    out = [np.asarray(q) for lv in levels for q in gen.lines(float(lv))]
    return [smooth(q, 2.5 * cell) for q in out if len(q) > 3 and np.hypot(*np.diff(q, axis=0).T).sum() >= minlen]


def flow_around(F, bodies):
    """F reshaped so its level lines part around each body and close behind it.

    F is any smooth field on a grid (ny x nx); ``bodies`` are boolean masks of the same shape. Inside a body the
    field is constant (its mean there), so the outline is itself a level line and no line can enter it; outside,
    the change is spread as smoothly as possible (Laplace), so the deformation fades with distance. The outer
    border of the grid keeps F unchanged."""
    F = np.asarray(F, float)
    ny, nx = F.shape
    fixed = np.zeros(F.shape, bool)
    fixed[[0, -1], :] = True
    fixed[:, [0, -1]] = True
    D = np.zeros(F.shape)                              # solve for the change, which is zero on the border
    for m in bodies:
        D[m] = F[m].mean() - F[m]
        fixed |= m
    idx = -np.ones(F.shape, int)
    free = ~fixed
    idx[free] = np.arange(free.sum())
    r, c = np.nonzero(free)
    k = idx[r, c]
    rows, cols, vals, rhs = [k], [k], [np.full(len(k), 4.0)], np.zeros(len(k))
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        j = idx[r + dr, c + dc]
        a = j >= 0
        rows.append(k[a]); cols.append(j[a]); vals.append(np.full(a.sum(), -1.0))
        rhs[~a] += D[(r + dr)[~a], (c + dc)[~a]]
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(k), len(k)))
    D[free] = spsolve(A.tocsc(), rhs)
    return F + D


def _dense(p, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, d[-1], max(int(np.ceil(d[-1] / step)) + 1, 2))
    return np.column_stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])])


def merge(lines, gap, ease=None, minlen=None):
    """Keep lines at least ``gap`` apart by letting the later one flow into its neighbour.

    Lines are taken in the order given (put the ones that must stay whole first). Where a line comes closer than
    ``gap`` to a line already drawn, it bends over the distance ``ease`` until it lies on that neighbour, and ends
    there, so the join is tangent; it leaves the neighbour the same way. World units."""
    ease = 8 * gap if ease is None else ease
    minlen = 2 * ease if minlen is None else minlen
    step, kept, pool, tree = gap / 4, [], np.empty((0, 2)), None
    for q in lines:
        p = _dense(np.asarray(q, float), step)
        if len(p) < 4:
            continue
        closed = np.hypot(*(p[0] - p[-1])) < 2 * step
        if tree is None:
            pieces = [p]
        else:
            d, j = tree.query(p)
            free = d >= gap
            if free.all():
                pieces = [p]
            elif not free.any():
                pieces = []
            else:
                if closed:                              # start inside a crowded run, so no free run is split
                    s = int(np.argmin(free)); p = np.vstack([p[s:-1], p[:s + 1]])
                    d, j = tree.query(p); free = d >= gap
                e = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
                pieces, m = [], int(np.ceil(ease / step))
                for a, b in zip(e[::2], e[1::2]):
                    if (b - a) * step < minlen:
                        continue
                    c = p[a:b].copy()
                    for end, cut in ((0, a > 0), (1, b < len(p))):
                        if not cut:
                            continue
                        c = c if end == 0 else c[::-1]
                        k = min(m, len(c) // 2)
                        near = pool[tree.query(c[:k])[1]]
                        w = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, k))
                        c[:k] += (near - c[:k]) * w[:, None]
                        c = c if end == 0 else c[::-1]
                    pieces.append(c)
        for c in pieces:
            kept.append(c); pool = np.vstack([pool, c])
        if pieces:
            tree = cKDTree(pool)
    return kept


def graded_disc(centre, radius, near, far, focus=(0.0, 0.0), n=721):
    """A dark disc whose rings breathe: spacing grows smoothly from ``near`` at the rim to ``far`` at the focus.

    ``focus`` is the offset of the innermost ring from the centre, as a share of the radius (|focus| < 1): the
    rings crowd on that side and open on the other, which reads as depth instead of a record."""
    lean = 1 - np.hypot(*focus)                           # rings close up by this much on the crowded side
    near, far, r, radii = near / lean, max(far, near) / lean, radius, []
    while r > far * 0.6:
        radii.append(r); r -= near + (far - near) * (1 - r / radius)
    t = np.linspace(0, 2 * np.pi, n)
    c, f = np.asarray(centre, float), np.asarray(focus, float) * radius
    return [c + f * (1 - q / radius) + q * np.column_stack([np.cos(t), np.sin(t)]) for q in radii]


def soft_fill(outline, near, far, holes=(), n=500):
    """Closed lines that fill any shape without repeating its outline: they start as the outline and relax into
    round loops, and the spacing opens from ``near`` (the tightest gap anywhere) towards ``far``. No seams, no
    ends. For the visible part of a hidden form, pass the visible outline. ``holes`` are outlines left empty."""
    P = np.asarray(outline, float)
    lo, hi = P.min(0), P.max(0)
    pad = (hi - lo).max() * 0.03
    X, Y = grid((lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad), n if hi[0] - lo[0] >= hi[1] - lo[1] else max(int(n * (hi[0] - lo[0]) / (hi[1] - lo[1])), 60))
    Q = np.column_stack([X.ravel(), Y.ravel()])
    inside = Path(P).contains_points(Q).reshape(X.shape)
    for h in holes:
        inside &= ~Path(np.asarray(h, float)).contains_points(Q).reshape(X.shape)
    idx = -np.ones(X.shape, int)
    idx[inside] = np.arange(inside.sum())
    r, c = np.nonzero(inside)
    k = idx[r, c]
    rows, cols, vals = [k], [k], [np.full(len(k), 4.0)]
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        j = idx[r + dr, c + dc]
        a = j >= 0
        rows.append(k[a]); cols.append(j[a]); vals.append(np.full(a.sum(), -1.0))
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(k), len(k)))
    cell = X[0, 1] - X[0, 0]
    U = np.zeros(X.shape)
    U[inside] = spsolve(A.tocsc(), np.full(len(k), cell ** 2))
    G = np.hypot(*np.gradient(U, cell))
    core = binary_erosion(inside, iterations=2)            # the gradient is unreliable in the border cells
    u, g = U[core], G[core]
    order = np.argsort(u)
    u, g = u[order], np.maximum.accumulate(g[order][::-1])[::-1]      # steepest slope at or above each level
    levels, v, top = [], 0.0, U.max()
    while True:
        gap = near + (far - near) * v / top
        v += gap * g[min(np.searchsorted(u, v), len(g) - 1)]
        if v >= top * 0.995:
            break
        levels.append(v)
    out = [np.vstack([P, P[:1]]) if np.hypot(*(P[0] - P[-1])) > 1e-9 else P]
    out += [np.asarray(h, float) for h in holes]
    return out + level_lines(U, X, Y, levels, minlen=3 * far)
