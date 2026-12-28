"""Pen-plotter export of controlled trajectories: an SVG in millimetres, one stroke colour per pen.

    python -m src.control.plot_export --system lorenz --models runs/control --out plots

Each panel is a rollout (do nothing, agent holding, agent orbiting). The two stroke
colours are two pens, so a plotter pipeline that splits by stroke colour gets two
layers; `--color-by` chooses what they mean (alternating loops by default). Two things make the lines safe to draw: curves are spline-smoothed
and simplified to a tolerance well under the pen tip, and a spacing rule lifts the pen
wherever the trajectory would run within `spacing` mm of ink already on the paper for
more than a few millimetres. Chaotic orbits bunch up and controlled ones repeat the
same loop; without the rule the wet lines overlap and damage the paper.
"""
import argparse
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from ..utils.svg_gcode import rdp_simplify
from . import chaos_env
from .chaos_env import ChaosControlEnv

PAPERS = {'a3': (297.0, 420.0), 'a4': (210.0, 297.0), 'a5': (148.0, 210.0)}
PENS = {'on': '#000000', 'off': '#d62828'}
Stroke = Tuple[str, np.ndarray]


def rollout(env: ChaosControlEnv, policy: Callable, seed: int = 10_003) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every integration step of one episode, whether each is on target, and the force applied at each."""
    trace: List[np.ndarray] = []
    applied: List[float] = []
    step = chaos_env.rk4_step

    def recording(*args, **kwargs):
        out = step(*args, **kwargs)
        trace.append(np.array(out, dtype=float))
        applied.append(float(args[4][env.system.force_axis]))
        return out

    obs, _ = env.reset(seed=seed)
    chaos_env.rk4_step = recording
    try:
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            done = terminated or truncated
    finally:
        chaos_env.rk4_step = step
    states = np.array(trace)
    if env.mode == 'draw':  # no target region: one pen
        return states, np.ones(len(states), dtype=bool), np.array(applied)
    spec = env.system
    distance = np.linalg.norm(states - env.fixed_point, axis=1)
    on = states[:, spec.axis] > spec.threshold if spec.task == 'side' else distance < env.radius
    if env.mode == 'orbit':
        on = on & (distance > env.inner)
    return states, on, np.array(applied)


COLOR_BY = ('target', 'pass', 'depth', 'force')


def pen_mask(env: ChaosControlEnv, states: np.ndarray, on: np.ndarray, force: np.ndarray,
             color_by: str = 'target', stripe: int = 1) -> np.ndarray:
    """Which samples the first pen draws; the second pen draws the rest.

    target  on target / off target (two-lobed systems come out one colour per lobe)
    pass    alternate pens every `stripe` loops of the orbit, so both pens run all over the drawing
    depth   split by the axis the drawing does not show: near half / far half
    force   the agent pushing hard / coasting
    """
    if color_by == 'target':
        return on
    if color_by == 'pass':
        height = states[:, plane(env)[1]]
        peak = np.r_[False, (height[1:-1] > height[:-2]) & (height[1:-1] >= height[2:]), False]
        return (np.cumsum(peak) // stripe) % 2 == 0
    if color_by == 'depth':
        hidden = states[:, ({0, 1, 2} - set(plane(env))).pop()]
        return hidden > np.median(hidden)
    if color_by == 'force':
        return np.abs(force) < 0.5 * env.max_force
    raise ValueError(f"color_by must be one of {COLOR_BY}")


def plane(env: ChaosControlEnv) -> Tuple[int, int]:
    return (0, 2) if env.system.task == 'side' else (0, 1)


def fit(points: np.ndarray, bounds: Tuple[np.ndarray, np.ndarray], box: Tuple[float, float, float, float]) -> np.ndarray:
    """Uniformly scale `points` from data `bounds` into `box` (x, y, w, h in mm), centred, y up."""
    lo, hi = bounds
    x, y, w, h = box
    scale = min(w / (hi[0] - lo[0]), h / (hi[1] - lo[1]))
    out = (points - (lo + hi) / 2) * scale
    out[:, 1] *= -1
    return out + np.array([x + w / 2, y + h / 2])


def densify(points: np.ndarray, on: np.ndarray, spacing: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
    """Cubic-spline resample of a page-space polyline to about `spacing` mm between points.

    The integrator takes few steps where the flow is fast, which shows as facets on the tight turns.
    """
    from scipy.interpolate import CubicSpline

    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    pieces = np.maximum(1, np.ceil(lengths / spacing).astype(int))
    t = np.concatenate([i + np.arange(n) / n for i, n in enumerate(pieces)] + [[len(points) - 1.0]])
    return CubicSpline(np.arange(len(points)), points)(t), on[np.round(t).astype(int)]


def strokes_from(points: np.ndarray, on: np.ndarray, spacing: float = 0.6, tolerance: float = 0.03,
                 min_length: float = 3.0, retrace: float = 3.0) -> List[Stroke]:
    """Split a page-space polyline (mm) into pen strokes that keep `spacing` mm between passes.

    A point is crowded when ink already on the paper, laid down by an earlier pass, lies within
    `spacing` of it. The pen lifts for a crowded stretch longer than `retrace` mm (a line running
    along another one); a shorter stretch is two lines crossing and is drawn.
    """
    from scipy.spatial import cKDTree

    points, on = densify(points, on)
    step = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1)]
    along = np.cumsum(step)
    neighbours = cKDTree(points).query_ball_point(points, spacing, return_sorted=True)
    keep = np.ones(len(points), dtype=bool)
    for i, near in enumerate(neighbours):
        # Ink within reach along the path is this same pass, not an earlier one.
        earlier = [j for j in near if j < i and along[i] - along[j] > 4 * spacing]
        keep[i] = not any(keep[j] for j in earlier)

    start = 0
    for i in range(1, len(points) + 1):
        if i == len(points) or keep[i] != keep[start]:
            if not keep[start] and step[start:i].sum() < retrace:
                keep[start:i] = True
            start = i

    strokes: List[Stroke] = []
    start = 0
    for i in range(1, len(points) + 1):
        if i == len(points) or keep[i] != keep[start] or on[i] != on[start]:
            if keep[start]:
                # Share the boundary point so black and red meet without a gap.
                run = points[start:min(i + 1, len(points))] if i < len(points) and keep[i] else points[start:i]
                if len(run) >= 2:
                    run = rdp_simplify(run, tolerance)
                    if np.linalg.norm(np.diff(run, axis=0), axis=1).sum() >= min_length:
                        strokes.append(('on' if on[start] else 'off', run))
            start = i
    return strokes


def drawn_length(strokes: Sequence[Stroke]) -> float:
    return float(sum(np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for _, s in strokes))


def write_svg(strokes: Sequence[Stroke], path: Path, page: Tuple[float, float], stroke_width: float = 0.3) -> None:
    w, h = page
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
             f'width="{w:g}mm" height="{h:g}mm" viewBox="0 0 {w:g} {h:g}">']
    for pen, colour in PENS.items():
        lines.append(f'<g id="pen-{pen}" inkscape:groupmode="layer" inkscape:label="{'black' if pen == 'on' else 'red'}" fill="none" '
                     f'stroke="{colour}" stroke-width="{stroke_width:g}" stroke-linecap="round" stroke-linejoin="round">')
        for name, pts in strokes:
            if name == pen:
                lines.append('<path d="M ' + ' L '.join(f'{x:.2f} {y:.2f}' for x, y in pts) + '"/>')
        lines.append('</g>')
    lines.append('</svg>')
    Path(path).write_text('\n'.join(lines))


def write_preview(strokes: Sequence[Stroke], path: Path, page: Tuple[float, float], stroke_width: float = 0.3) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    w, h = page
    fig = plt.figure(figsize=(w / 25.4, h / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor('#f6f1e7')
    for pen, pts in strokes:
        ax.plot(pts[:, 0], pts[:, 1], color=PENS[pen], lw=stroke_width / 25.4 * 72, solid_capstyle='round')
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def export_system(system: str, policies: Dict[str, Tuple[str, Callable]], out: Path, paper: str = 'a4',
                  margin: float = 15.0, gutter: float = 8.0, episode_steps: int = 1200, seed: int = 10_003,
                  tip: float = 0.3, spacing: float = 0.9, color_by: str = 'target',
                  stripe: int = 1) -> Dict[str, Dict[str, float]]:
    """Write one full-page SVG per panel plus a landscape triptych, all at one shared scale.

    `policies` maps a panel name to (env mode, policy). Returns drawn length and stroke count per file.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    short, long = PAPERS[paper]
    runs = {}
    for name, (mode, policy) in policies.items():
        env = ChaosControlEnv(system, mode=mode, episode_steps=episode_steps)
        states, on, force = rollout(env, policy, seed)
        runs[name] = (states[:, plane(env)], pen_mask(env, states, on, force, color_by, stripe))
    everything = np.concatenate([xy for xy, _ in runs.values()])
    bounds = (everything.min(axis=0), everything.max(axis=0))
    portrait = (bounds[1] - bounds[0])[1] > (bounds[1] - bounds[0])[0]

    report = {}

    def save(stem: str, strokes: List[Stroke], page: Tuple[float, float]) -> None:
        write_svg(strokes, out / f'{stem}.svg', page, tip)
        write_preview(strokes, out / f'{stem}.png', page, tip)
        report[stem] = {'strokes': len(strokes), 'drawn_mm': round(drawn_length(strokes), 1),
                        'page_mm': list(page)}

    page = (short, long) if portrait else (long, short)
    for name, (xy, on) in runs.items():
        box = (margin, margin, page[0] - 2 * margin, page[1] - 2 * margin)
        save(f'{system}_{name}', strokes_from(fit(xy, bounds, box), on, spacing), page)

    wide = (long, short)
    panel_w = (wide[0] - 2 * margin - gutter * (len(runs) - 1)) / len(runs)
    triptych: List[Stroke] = []
    for k, (xy, on) in enumerate(runs.values()):
        box = (margin + k * (panel_w + gutter), margin, panel_w, wide[1] - 2 * margin)
        triptych += strokes_from(fit(xy, bounds, box), on, spacing)
    save(f'{system}_triptych', triptych, wide)
    return report


def main() -> None:
    from stable_baselines3 import PPO

    from .policies import do_nothing

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--system', choices=sorted(chaos_env.SYSTEMS), required=True)
    parser.add_argument('--models', required=True, help='Folder with <system>_<mode>.zip for any of hold, orbit, draw')
    parser.add_argument('--out', default='plots')
    parser.add_argument('--paper', choices=sorted(PAPERS), default='a4')
    parser.add_argument('--tip', type=float, default=0.3, help='Pen tip width in mm')
    parser.add_argument('--spacing', type=float, default=None,
                        help='Minimum distance in mm between two passes of the pen (default: three times the tip)')
    parser.add_argument('--color-by', choices=COLOR_BY, default='pass', help='What the two pens mean')
    parser.add_argument('--stripe', type=int, default=1, help='Loops per pen when colouring by pass')
    parser.add_argument('--steps', type=int, default=1200, help='Control steps per rollout (more = more ink)')
    args = parser.parse_args()

    policies = {'free': ('hold', do_nothing)}
    for mode in chaos_env.MODES[1:] + chaos_env.MODES[:1]:
        if not (Path(args.models) / f'{args.system}_{mode}.zip').exists():
            continue
        model = PPO.load(Path(args.models) / f'{args.system}_{mode}', device='cpu')
        policies[mode] = (mode, lambda obs, m=model: m.predict(obs, deterministic=True)[0])
    for stem, row in export_system(args.system, policies, Path(args.out), args.paper, episode_steps=args.steps,
                                   tip=args.tip, spacing=args.spacing or 3 * args.tip, color_by=args.color_by,
                                   stripe=args.stripe).items():
        print(f"{stem:<22}{row['strokes']:>6} strokes{row['drawn_mm']:>10.0f} mm drawn")


if __name__ == '__main__':
    main()
