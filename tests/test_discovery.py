"""Discovery score: path length, self-overlap and the combined ranking."""
import numpy as np

from src.discovery import (SCORE_WEIGHTS, _compute_overlap, _compute_path_length,
                           discover_attractors, rank_candidates)


def circle(laps: float, n: int = 4000) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi * laps, n)
    return np.column_stack([np.cos(t), np.sin(t), np.zeros(n)])


def test_path_length_of_a_diagonal_is_one_diagonal():
    line = np.column_stack([np.linspace(0, 3, 50), np.linspace(0, 4, 50), np.zeros(50)])
    assert np.isclose(_compute_path_length(line), 1.0)


def test_path_length_grows_with_laps():
    assert np.isclose(_compute_path_length(circle(3)), 3 * _compute_path_length(circle(1)), rtol=1e-2)


def test_overlap_separates_single_pass_from_retracing():
    assert _compute_overlap(circle(1)) < 0.05
    assert _compute_overlap(circle(10)) > 0.85


def test_weights_sum_to_one():
    assert np.isclose(sum(SCORE_WEIGHTS.values()), 1.0)


def test_rank_candidates_orders_by_score():
    best = {'coverage': 0.02, 'lyapunov': 1.0, 'path_length': 40.0, 'overlap': 0.1}
    middle = {'coverage': 0.02, 'lyapunov': 1.0, 'path_length': 40.0, 'overlap': 0.9}
    worst = {'coverage': 0.01, 'lyapunov': 0.2, 'path_length': 10.0, 'overlap': 0.9}
    ranked = rank_candidates([worst, best, middle])
    assert ranked == [best, middle, worst]
    assert np.isclose(best['score'], 1.0)
    assert np.isclose(middle['score'], 0.8)
    assert np.isclose(worst['score'], 0.0)


def test_rank_candidates_overlap_breaks_a_coverage_tie():
    """Coverage-only ranking could not tell these two apart."""
    clean = {'coverage': 0.02, 'lyapunov': 0.9, 'path_length': 30.0, 'overlap': 0.2}
    smudged = {'coverage': 0.02, 'lyapunov': 0.9, 'path_length': 30.0, 'overlap': 0.8}
    assert rank_candidates([smudged, clean])[0] is clean


def test_discover_attractors_returns_scored_candidates(config, tmp_output_dir):
    np.random.seed(0)
    results = discover_attractors('Lorenz', config, n_candidates=4, output_dir=tmp_output_dir)
    assert results, "no strange attractor among 4 Lorenz candidates"
    scores = [r['score'] for r in results]
    assert scores == sorted(scores, reverse=True)
    for r in results:
        assert {'coverage', 'lyapunov', 'path_length', 'overlap', 'score'} <= r.keys()
        assert 0 <= r['overlap'] <= 1 and r['path_length'] > 0
