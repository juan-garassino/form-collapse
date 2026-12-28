"""ISLANDS: the kicked rotor drawn round. Angle on the sheet = angle of the rotor, radius = its speed.

Each line is one starting state of the rotor, followed for thousands of kicks: it keeps to a closed curve for ever.
Where no line is drawn, the rotor is chaotic. curves_<K>.npz comes from curves.py."""
import pathlib
from page import *
from field import *
from forms import *
import chaos
from matplotlib.path import Path as Outline

TAU = 2 * np.pi
W0, H0 = 267.0, 180.0
SET = dict(K=0.96, c=(96, 90), scale=12.8, r0=2.6, tau=-0.3, rot=2.3, low=-2.7, pole=-0.9,
           island=1.25, open=0.8, ring=2.0, sea=2.0, thin=1.5, heart=0.3)


def closed_curves(s):
    """Every stored curve, repeated once per turn of speed (the map repeats every 2 pi), wound round the page centre."""
    z = np.load(pathlib.Path(__file__).parent / f"curves_{s['K']}.npz"); out = []
    for q, m in zip(z["curves"].astype(float), z["kind"]):
        q = q[np.isfinite(q[:, 0])].copy(); q[-1] = q[0] + (TAU if m == 0 else 0) * np.array([1, 0])
        q[:, 1] -= np.floor((q[:, 1].max() + q[:, 1].min()) / 2 / TAU + 1e-6) * TAU
        for n in range(-1, 4):
            p = q[:, 1] + n * TAU; r = s["scale"] * (s["r0"] + p)
            if p.min() < (s["low"] if m == 1 else s["pole"]): continue                  # the page centre stays empty
            th = q[:, 0] + s["tau"] * p + s["rot"]                                # tau: share of the time between two kicks
            xy = np.column_stack([s["c"][0] + r * np.cos(th), s["c"][1] + r * np.sin(th)])
            if not ((xy > 0) & (xy < (W0, H0))).all(1).any(): continue
            area = 0.5 * abs((xy[:, 0] * np.roll(xy[:, 1], 1) - xy[:, 1] * np.roll(xy[:, 0], 1)).sum())
            if np.hypot(xy[:, 0] - W0, xy[:, 1] - H0).min() < 22: continue            # by hand: no lone line in the far corner
            out.append((int(m), area, densify(xy, 0.35), xy))
    return out


def start_at_tip(q, step=0.5):
    """Same closed loop, begun so that both its sharp tips fall on the points the page keeps (every `step` mm)."""
    out = ((q < 0) | (q > (W0, H0))).any(1)
    if out.any(): q = np.roll(q[:-1], -int(np.argmax(out[:-1])), axis=0); return np.vstack([q, q[:1]])      # leaves the page: begin off it
    q = densify(q, 0.05)[:-1]; k = 8; v = np.roll(q, -k, 0) - q; w = q - np.roll(q, k, 0)
    bend = np.abs(np.arctan2(w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0], (w * v).sum(1))); i = int(np.argmax(bend)); far = bend.copy()
    d = np.abs(np.arange(len(q)) - i); far[np.minimum(d, len(q) - d) < len(q) // 5] = 0; j = int(np.argmax(far))
    rest = ((j - i) % len(q) * 0.05 + step / 2) % step - step / 2
    q = np.roll(q, -(i + int(round(rest / 2 / 0.05))), axis=0); return np.vstack([q, q[:1]])


def choose(curves, s):
    """Rings first, then islands from large to small: a curve is drawn only if the pen has room for it."""
    curves = sorted(curves, key=lambda c: (c[0] > 0, -c[1])); kept = []
    for m, area, q, fine in curves:
        long = np.hypot(*np.diff(q, axis=0).T).sum(); thick = 2.5 * area / long
        inside = None
        if kept:
            boxes = [k for k, c in enumerate(kept) if c["m"] and c["area"] > area and c["path"].contains_point(q.mean(0) if m == 0 else q[0])]
            inside = min(boxes, key=lambda k: kept[k]["area"]) if boxes and m else None
        if m and thick < s["thin"] and (inside is None or kept[inside]["m"] != m): continue                    # slivers are left to the sea
        root = kept[inside]["root"] if inside is not None else None
        depth = 1 - np.sqrt(area / kept[root]["area"]) if root is not None and kept[root]["m"] == m else 0; share = area / kept[root]["area"] if root is not None else 1.0
        near = s["ring"] if m == 0 else s["island"] * (1 + s["open"] * depth) if inside is not None else s["sea"]
        if inside is not None and (long < 7 or thick < 0.9): continue
        ok = True
        for c in kept:
            if (q.min(0) > c["hi"] + near).any() or (q.max(0) < c["lo"] - near).any(): continue
            if c["tree"].query(q[::4], distance_upper_bound=near)[0].min() < near: ok = False; break
        if not ok: continue
        k = len(kept); kept.append(dict(m=m, share=share, area=area, q=fine, lo=q.min(0), hi=q.max(0), tree=cKDTree(q), path=Outline(q), root=k if root is None else root))
    return kept


def piece(**change):
    s = {**SET, **change}; kept = choose(closed_curves(s), s)
    pick = lambda f: [start_at_tip(c["q"]) if c["m"] else c["q"] for c in kept if f(c)]; heart = lambda c: c["share"] < s["heart"]
    return {"layers": [("coasts", BLACK, pick(lambda c: c["m"] and not heart(c))), ("hearts", BLUE, pick(lambda c: c["m"] and heart(c))),
                       ("last rings", RED, pick(lambda c: c["m"] == 0))], "bounds": (0, 0, W0, H0)}
