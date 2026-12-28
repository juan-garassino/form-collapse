"""One line is one ball rolling straight on an oval table. See NOTES.md; paths come from sim.py."""
from pathlib import Path

import numpy as np
from page import *

HERE = Path(__file__).parent
TILT = np.radians(12.0)
SKIP = 3        # near the hidden curve a chord hands over to the 3rd next one, where the two cross almost in line
EASE = 6.0      # mm on each side of that crossing over which one glides into the other
RETURN = 16.0   # degrees: a ball thrown back this close to its own way in would only darken the beam; not drawn again


def piece():
    d = np.load(HERE / "paths.npz")
    turn = np.array([[np.cos(TILT), np.sin(TILT)], [-np.sin(TILT), np.cos(TILT)]])
    ring, lam = d["ring"], float(d["lam"])
    A, B = d["table"]
    t = np.linspace(0, 2 * np.pi, 1441)
    hidden = np.column_stack([np.sqrt(A * A - lam) * np.cos(t), np.sqrt(B * B - lam) * np.sin(t)])

    n = len(ring) - 1
    # order the chords by where they touch the hidden curve
    c = np.roll(ring[:-1], -1, axis=0) - ring[:-1]
    normal = np.column_stack([c[:, 1], -c[:, 0]])
    normal *= np.sign((normal * ring[:-1]).sum(1))[:, None]
    order = np.argsort(np.arctan2(normal[:, 1] * np.sqrt(B * B - lam), normal[:, 0] * np.sqrt(A * A - lam)))
    place = np.argsort(order)

    def meet(i, j):
        """Crossing of chords i and j."""
        t = np.linalg.solve(np.column_stack([c[i], -c[j]]), ring[j] - ring[i])[0]
        return ring[i] + t * c[i]

    unit = c / np.hypot(*c.T)[:, None]

    def glide(i, j):
        """From the middle of the handover between chords i (ending) and j (starting) out along j: half a Bezier curve."""
        x = meet(i, j)
        s = np.linspace(0.5, 1, 40)[:, None]
        return (1 - s)**2 * (x - EASE * unit[i]) + 2 * s * (1 - s) * x + s**2 * (x + EASE * unit[j])

    def arrive(i, j):
        """The other half: along i up to the middle of the handover."""
        x = meet(i, j)
        s = np.linspace(0, 0.5, 40)[:, None]
        return (1 - s)**2 * (x - EASE * unit[i]) + 2 * s * (1 - s) * x + s**2 * (x + EASE * unit[j])

    bounces = []
    for i in range(n):                                # one stroke per bounce: in along chord i-1, wall, out along chord i
        k = (i - 1) % n
        first = np.vstack([glide(order[(place[k] + SKIP) % n], k), ring[i]])
        size = np.hypot(*np.diff(first, axis=0).T).sum()
        u = first[1] - first[0]                       # finish() samples every 0.5 mm: let a sample fall on the corner
        first = np.vstack([first[0] - u / np.hypot(*u) * (0.5 - size % 0.5), first])
        bounces.append(np.vstack([first, arrive(i, order[(place[i] - SKIP) % n])]))
    fan = d["fan"] @ turn
    a, b = fan[:, 0] - fan[:, 1], fan[:, 2] - fan[:, 1]
    back = np.degrees(np.arccos((a * b).sum(1) / np.hypot(*a.T) / np.hypot(*b.T))) < RETURN
    return {"layers": [("never touches the stone", BLACK, [hidden @ turn] + [q @ turn for q in bounces]),
                       ("neighbours, before", RED, list(fan[:, :2])),
                       ("the same balls, after", BLUE, list(fan[~back][:, 1:]))],
            "bounds": (-133.5, -90, 133.5, 90)}
