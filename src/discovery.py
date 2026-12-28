"""Attractor discovery engine — find interesting parameter regimes.

Candidates classified as strange attractors are ranked by a plot-quality score:

    score = 0.4 * coverage + 0.2 * lyapunov + 0.2 * path_length + 0.2 * (1 - overlap)

coverage     fraction of occupied voxels in a 50^3 grid over the bounding box (fills space)
lyapunov     maximal Lyapunov exponent, Rosenstein estimate (how chaotic)
path_length  length of the xy-projected polyline in bounding-box diagonals (ink on paper)
overlap      fraction of pen visits to a 64x64 xy cell that was already inked (retracing)

All four terms are min-max normalised over the candidates of the run, so the
score ranks candidates against each other and is not comparable between runs.
"""
import logging
import numpy as np
from typing import Dict, Any, List, Optional

from .utils.config import generate_params_lhs
from .attractors.simulators import adaptive_simulation, compute_lyapunov_exponent, classify_attractor, SYSTEM_FUNCTIONS
from .utils.visualization import plot_attractor

logger = logging.getLogger(__name__)


def discover_attractors(
    system_name: str,
    config: Dict[str, Any],
    n_candidates: int = 500,
    output_dir: str = "results/discovery",
    top_n: int = 25,
) -> List[Dict[str, Any]]:
    """Run n_candidates parameter sets, keep strange attractors, rank by score (see module docstring)."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    system_config = config['systems'][system_name]
    func_name = system_config['func']

    param_sets = generate_params_lhs(config, system_name, n_candidates)

    results = []
    for i, params in enumerate(param_sets):
        if (i + 1) % 50 == 0:
            logger.info(f"Discovery: {i+1}/{n_candidates} candidates tested")

        try:
            success, data, message = adaptive_simulation(
                system_name, func_name, params,
                params.get('sim_time', 10),  # shorter for speed
                params.get('sim_steps', 5000),
                max_attempts=3, max_time=10.0,
                scale=system_config['scale'],
            )

            if not success or data is None:
                continue

            dt = params.get('sim_time', 10) / params.get('sim_steps', 5000)
            mle = compute_lyapunov_exponent(data, dt=dt)
            classification, metrics = classify_attractor(data, mle)

            if classification == "strange_attractor":
                results.append({
                    'params': params,
                    'classification': classification,
                    'lyapunov': mle,
                    'coverage': _compute_coverage(data, grid_size=50),
                    'path_length': _compute_path_length(data),
                    'overlap': _compute_overlap(data),
                    'data': data,
                })
        except Exception as e:
            logger.debug(f"Candidate {i} failed: {e}")
            continue

    logger.info(f"Discovery: {len(results)}/{n_candidates} strange attractors found")

    return rank_candidates(results)[:top_n]


SCORE_WEIGHTS = {'coverage': 0.4, 'lyapunov': 0.2, 'path_length': 0.2, 'overlap': 0.2}


def rank_candidates(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add a 'score' to each candidate and return them best first."""
    if not results:
        return []

    def normalised(key: str) -> np.ndarray:
        values = np.array([r[key] for r in results], dtype=float)
        span = values.max() - values.min()
        return (values - values.min()) / span if span > 0 else np.ones_like(values)

    scores = (
        SCORE_WEIGHTS['coverage'] * normalised('coverage')
        + SCORE_WEIGHTS['lyapunov'] * normalised('lyapunov')
        + SCORE_WEIGHTS['path_length'] * normalised('path_length')
        + SCORE_WEIGHTS['overlap'] * (1 - normalised('overlap'))
    )
    for result, score in zip(results, scores):
        result['score'] = float(score)
    return sorted(results, key=lambda r: r['score'], reverse=True)


def _unit_xy(data: np.ndarray) -> np.ndarray:
    """xy projection scaled into the unit square, aspect ratio preserved."""
    xy = data[:, :2]
    mins = xy.min(axis=0)
    extent = (xy.max(axis=0) - mins).max()
    return (xy - mins) / (extent if extent > 0 else 1.0)


def _compute_path_length(data: np.ndarray) -> float:
    """Length of the xy polyline in units of its bounding-box diagonal."""
    xy = data[:, :2]
    diagonal = np.linalg.norm(xy.max(axis=0) - xy.min(axis=0))
    if diagonal == 0:
        return 0.0
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() / diagonal)


def _compute_overlap(data: np.ndarray, grid_size: int = 64) -> float:
    """Fraction of pen visits to an xy grid cell that had already been inked.

    A visit is one entry of the path into a cell. 0 means every cell is entered
    once; values near 1 mean the pen keeps retracing the same cells.
    """
    cells = np.clip((_unit_xy(data) * grid_size).astype(int), 0, grid_size - 1)
    cell_ids = cells[:, 0] * grid_size + cells[:, 1]
    visits = cell_ids[np.concatenate(([True], np.diff(cell_ids) != 0))]
    return float(1 - len(np.unique(visits)) / len(visits))


def _compute_coverage(data: np.ndarray, grid_size: int = 50) -> float:
    """Count fraction of occupied voxels in bounding grid."""
    mins = data.min(axis=0)
    maxs = data.max(axis=0)
    ranges = maxs - mins
    ranges[ranges == 0] = 1.0

    normalized = ((data - mins) / ranges * (grid_size - 1)).astype(int)
    normalized = np.clip(normalized, 0, grid_size - 1)

    voxels = set(map(tuple, normalized))
    return len(voxels) / (grid_size ** 3)


def create_gallery(results: List[Dict[str, Any]], output_dir: str, system_name: str = "") -> str:
    """Create a grid of thumbnails with param annotations."""
    import matplotlib.pyplot as plt
    import os

    n = len(results)
    if n == 0:
        return ""

    cols = min(5, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows),
                              subplot_kw={'projection': '3d'})
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[np.newaxis, :]
    elif cols == 1:
        axes = axes[:, np.newaxis]

    for i, result in enumerate(results):
        r, c = i // cols, i % cols
        ax = axes[r, c]
        data = result['data']
        # Normalize
        d_min, d_max = data.min(axis=0), data.max(axis=0)
        d_range = d_max - d_min
        d_range[d_range == 0] = 1
        nd = (data - d_min) / d_range

        ax.plot(nd[:, 0], nd[:, 1], nd[:, 2], lw=0.3, alpha=0.8)
        ax.set_title(f"score={result['score']:.2f} MLE={result['lyapunov']:.3f}\n"
                     f"cov={result['coverage']:.3f} overlap={result['overlap']:.2f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])

    # Hide unused axes
    for i in range(n, rows * cols):
        r, c = i // cols, i % cols
        axes[r, c].set_visible(False)

    plt.suptitle(f"{system_name} Discovery Gallery (top {n})", fontsize=14)
    plt.tight_layout()

    gallery_path = os.path.join(output_dir, f"{system_name}_discovery_gallery.png")
    fig.savefig(gallery_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    logger.info(f"Gallery saved: {gallery_path}")
    return gallery_path
