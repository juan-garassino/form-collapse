"""Studio kit, art side: hidden-line 3D surfaces, hatching for tone, outline type.

All functions return world polylines (N x 2 arrays) ready to go into a layer.
"""
import numpy as np
from matplotlib.path import Path as MPath


class Camera:
    """Orthographic camera looking at the origin. azim turns about z, elev tilts down (degrees)."""

    def __init__(self, azim=35.0, elev=28.0):
        a, e = np.radians(azim), np.radians(elev)
        self.right = np.array([-np.sin(a), np.cos(a), 0.0])
        self.fwd = np.array([-np.cos(a) * np.cos(e), -np.sin(a) * np.cos(e), -np.sin(e)])   # into the screen
        self.up = np.cross(self.right, self.fwd)

    def project(self, p):
        """(N, 3) points -> (N, 2) screen coordinates and (N,) depth (larger = farther)."""
        p = np.asarray(p, float)
        return np.column_stack([p @ self.right, p @ self.up]), p @ self.fwd


class HiddenLine:
    """Depth buffer for hidden-line drawing. Add opaque surfaces, then ask which parts of 3D curves show."""

    def __init__(self, cam, bounds, res=1400):
        self.cam = cam; self.x0, self.y0, self.x1, self.y1 = bounds
        self.nx = res; self.ny = max(int(res * (self.y1 - self.y0) / (self.x1 - self.x0)), 2)
        self.z = np.full((self.ny, self.nx), np.inf)

    def _pix(self, s):
        return ((s[:, 0] - self.x0) / (self.x1 - self.x0) * (self.nx - 1), (s[:, 1] - self.y0) / (self.y1 - self.y0) * (self.ny - 1))

    def add_surface(self, P):
        """P: (U, V, 3) grid of points on an opaque surface. Splatted densely into the depth buffer."""
        U, V, _ = P.shape; k = 6
        u = np.linspace(0, U - 1, (U - 1) * k + 1); v = np.linspace(0, V - 1, (V - 1) * k + 1)
        iu, iv = np.floor(u).astype(int).clip(0, U - 2), np.floor(v).astype(int).clip(0, V - 2)
        fu, fv = (u - iu)[:, None, None], (v - iv)[None, :, None]
        A, B, C, D = P[iu][:, iv], P[iu + 1][:, iv], P[iu][:, iv + 1], P[iu + 1][:, iv + 1]
        Q = (A * (1 - fu) * (1 - fv) + B * fu * (1 - fv) + C * (1 - fu) * fv + D * fu * fv).reshape(-1, 3)
        s, d = self.cam.project(Q); px, py = self._pix(s)
        ok = (px >= 0) & (px <= self.nx - 1) & (py >= 0) & (py <= self.ny - 1)
        ix, iy = np.rint(px[ok]).astype(int), np.rint(py[ok]).astype(int)
        np.minimum.at(self.z, (iy, ix), d[ok])
        from scipy.ndimage import minimum_filter
        self.z = minimum_filter(self.z, size=3)           # close pinholes between splats
        return self

    def visible(self, curve3d, eps=None):
        """Split a 3D curve into the screen polylines not hidden by the surfaces added so far."""
        s, d = self.cam.project(curve3d); px, py = self._pix(s)
        inside = (px >= 0) & (px <= self.nx - 1) & (py >= 0) & (py <= self.ny - 1) & np.isfinite(d)
        ix, iy = np.rint(np.where(inside, px, 0)).astype(int), np.rint(np.where(inside, py, 0)).astype(int)
        eps = eps if eps is not None else 0.012 * (self.x1 - self.x0)
        show = ~inside | (d <= self.z[iy, ix] + eps)
        show &= np.isfinite(s).all(1)
        idx = np.flatnonzero(np.diff(np.r_[0, show.astype(int), 0]))
        return [s[a:b] for a, b in zip(idx[::2], idx[1::2]) if b - a > 1]


def hatch(polygon, spacing, angle=0.0, tone=None):
    """Parallel lines filling a closed polygon (N x 2). spacing in world units; angle in degrees.
    tone: optional function (x, y) -> 0..1; where given, a line is drawn only where tone exceeds the
    line's own threshold, so line density follows tone (a plotter's gradient)."""
    poly = np.asarray(polygon, float); path = MPath(poly); a = np.radians(angle)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); q = poly @ R.T
    lo, hi = q.min(0), q.max(0); out = []
    for k, y in enumerate(np.arange(lo[1] + spacing / 2, hi[1], spacing)):
        x = np.arange(lo[0], hi[0], spacing / 6)
        pts = np.column_stack([x, np.full_like(x, y)]) @ R
        keep = path.contains_points(pts)
        if tone is not None:
            keep &= tone(pts[:, 0], pts[:, 1]) > ((k * 0.618034) % 1.0)
        idx = np.flatnonzero(np.diff(np.r_[0, keep.astype(int), 0]))
        segs = [pts[i:j] for i, j in zip(idx[::2], idx[1::2]) if j - i > 1]
        out += [s[::-1] for s in segs] if k % 2 else segs            # boustrophedon: short pen travel
    return out


def text(string, x, y, height, font="DejaVu Sans", bold=True, anchor="left"):
    """Outline lettering as polylines, baseline at (x, y), cap height about `height` world units."""
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    tp = TextPath((0, 0), string, size=1.0, prop=FontProperties(family=font, weight="bold" if bold else "normal"))
    polys = [np.asarray(p) for p in tp.to_polygons(closed_only=False)]
    if not polys: return []
    w = max(p[:, 0].max() for p in polys); k = height / 0.73
    dx = {"left": 0.0, "center": -w * k / 2, "right": -w * k}[anchor]
    return [p * k + [x + dx, y] for p in polys]


def contour_fill(outlines, spacing, tone=None, res=None):
    """Fill a shape with lines that FOLLOW ITS OWN OUTLINE: closed loops at spacing/2, 3*spacing/2, ... inside
    the edge (a solid disc becomes concentric circles, a crescent becomes nested crescents). No parallel hatch,
    no zigzag joins, no clipped ends: every stroke is a closed curve, so the boundary is native.
    outlines: one closed polygon (N x 2) or a list of them; overlapping polygons punch holes (even-odd).
    spacing in world units. tone: optional (x, y) -> 0..1; loops are dropped where tone is low, opening the fill.
    Returns a list of closed polylines, outermost first."""
    from contourpy import contour_generator
    from scipy.ndimage import distance_transform_edt
    polys = [np.asarray(outlines, float)] if np.ndim(outlines[0]) == 1 else [np.asarray(p, float) for p in outlines]
    lo = np.min([p.min(0) for p in polys], axis=0) - spacing; hi = np.max([p.max(0) for p in polys], axis=0) + spacing
    h = res or max(spacing / 12.0, max(hi - lo) / 3200.0)
    xs, ys = np.arange(lo[0], hi[0] + h, h), np.arange(lo[1], hi[1] + h, h)
    X, Y = np.meshgrid(xs, ys); pts = np.column_stack([X.ravel(), Y.ravel()])
    inside = np.zeros(len(pts), bool)
    for p in polys:
        inside ^= MPath(p).contains_points(pts)
    inside = inside.reshape(X.shape)
    D = (distance_transform_edt(inside) - distance_transform_edt(~inside)) * h      # signed distance to the edge
    from scipy.ndimage import gaussian_filter
    D = gaussian_filter(D, 2.0)                                                     # round off pixel facets
    gen = contour_generator(xs, ys, D); out = []; k = 0
    while True:
        level = spacing * (k + 0.5)
        if level >= D.max(): break
        for c in gen.lines(level):
            if len(c) < 8: continue
            if tone is not None and tone(c[:, 0], c[:, 1]).mean() <= ((k * 0.618034) % 1.0): continue
            out.append(np.vstack([c, c[:1]]) if not np.allclose(c[0], c[-1]) else c)
        k += 1
    return out


def _resample(c, n):
    c = np.asarray(c, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]; u = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(u, s, c[:, 0]), np.interp(u, s, c[:, 1])])


def flow_fill(edge_a, edge_b, spacing, n=600):
    """Tone made of lines that FLOW along a form, from edge_a to edge_b (both N x 2, same direction).
    Closed edges (a ring): every line is a whole closed curve blended between the two edges, so no seam.
    Open edges (crescent, leaf, wedge): evenly spaced lines run alongside edge_a, and each one ends exactly
    where it meets edge_b, so no line stops in mid-air and there is no common cut. Make the two edges meet at
    the tips. Choose as edge_a the edge whose curve the form should echo. World units; edges are included."""
    A, B = np.asarray(edge_a, float), np.asarray(edge_b, float)
    closed = np.allclose(A[0], A[-1]) and np.allclose(B[0], B[-1])
    if closed:                                              # start both loops at the same bearing
        m = B[:-1].mean(0); a0 = A[0] - m; a0 = a0 / np.hypot(*a0); d = B[:-1] - m
        k = int(np.argmax(d @ a0 / np.hypot(*d.T))); B = np.vstack([B[k:-1], B[:k + 1]])
    A, B = _resample(A, n), _resample(B, n); width = np.hypot(*(B - A).T)
    if closed:
        m = max(int(width.max() / spacing), 1) if width.min() >= 0.45 * width.max() else max(int(width.min() / spacing), 1)
        return [A + (B - A) * k / m for k in range(m + 1)]
    out = [A, B]; unit = (B - A) / np.maximum(width, 1e-9)[:, None]; k = 1
    while k * spacing < width.max():
        over = width - k * spacing; keep = over > 0
        idx = np.flatnonzero(np.diff(np.r_[0, keep.astype(int), 0]))
        for i, j in zip(idx[::2], idx[1::2]):
            c = A[i:j] + unit[i:j] * k * spacing
            if i > 0:                                        # land exactly on edge_b, not one sample short
                f = over[i] / (over[i] - over[i - 1]); c = np.vstack([B[i] + (B[i - 1] - B[i]) * f, c])
            if j < n:
                f = over[j - 1] / (over[j - 1] - over[j]); c = np.vstack([c, B[j - 1] + (B[j] - B[j - 1]) * f])
            if len(c) > 8: out.append(c)
        k += 1
    return out
