"""Three stars, one family of neighbouring starts: they meet, dance one figure of eight, and throw each other off the page."""
from pathlib import Path
from page import *
A = np.load(Path(__file__).parent / "paths.npz")["A"]            # starts x time x star x (x, y)
CX, CY, HALF = -0.38, 0.0, 2.06                                  # the window: hand-set
B = (CX - HALF, CY - HALF * 180 / 267, CX + HALF, CY + HALF * 180 / 267)

def on_page(q):
    """The path from its last entry before the dance to its first exit after it."""
    m = len(q) // 2; out = (q[:, 0] < B[0]) | (q[:, 0] > B[2]) | (q[:, 1] < B[1]) | (q[:, 1] > B[3])
    a = np.flatnonzero(out[:m]); b = np.flatnonzero(out[m:]); return q[a[-1] if len(a) else 0: (m + b[0] if len(b) else len(q)) + 1]

def piece():
    return {"layers": [(name, col, [on_page(p[:, k]) for p in A]) for k, name, col in
                       ((0, "first star", BLACK), (1, "second star", RED), (2, "third star", BLUE))], "bounds": B}
