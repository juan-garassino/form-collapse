"""The studio's chaos kit against known values, and a mini control run."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studio" / "kit"))
import chaos  # noqa: E402


def test_lorenz_fixed_points():
    q = chaos.fixed_points("lorenz"); s = np.sqrt(72)
    assert np.allclose(q, [[-s, -s, 27], [0, 0, 0], [s, s, 27]], atol=1e-6)


def test_lyapunov_exponents():
    assert abs(chaos.lyapunov("lorenz", 200) - 0.906) < 0.06
    assert abs(chaos.lyapunov("rossler", 500, 0.02) - 0.071) < 0.025


def test_shortest_lorenz_orbit_closes():
    found = [o for o in (chaos.upo("lorenz", p, T) for p, T in chaos.near_returns("lorenz", 150, shortest=1.4, longest=1.7, close=1.5, most=12)) if o]
    assert found and min(abs(T - 1.5587) for _, T in found) < 1e-3          # the known shortest orbit, one turn on each side
    c, _ = found[0]; assert np.linalg.norm(c[0] - c[-1]) < 1e-6


def test_small_push_holds_the_orbit():
    orbit = next(o for o in (chaos.upo("lorenz", p, T) for p, T in chaos.near_returns("lorenz", 150, shortest=1.4, longest=1.7, close=1.5, most=12)) if o)[0]
    path, push = chaos.held("lorenz", orbit[0] + 0.3, orbit, 12.0)
    far = np.min(np.linalg.norm(path[-600:, None] - orbit[None], axis=2), axis=1)
    assert far.max() < 0.3 and push[-600:].mean() < 3
