"""Plotter export: smoothing, the ink cap and the SVG it writes."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from src.control.plot_export import densify, drawn_length, export_system, fit, strokes_from, write_svg
from src.control.policies import do_nothing


def circle(turns: float, n: int = 400, r: float = 40.0) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi * turns, n)
    return np.c_[100 + r * np.cos(a), 100 + r * np.sin(a)]


def test_densify_smooths_a_coarse_curve():
    coarse = circle(1, n=13)
    fine, on = densify(coarse, np.ones(len(coarse), bool))
    assert np.linalg.norm(np.diff(fine, axis=0), axis=1).max() < 0.4
    assert np.abs(np.linalg.norm(fine - 100, axis=1) - 40).max() < 0.5 and len(on) == len(fine)


def test_spacing_rule_lifts_the_pen_on_retraces_and_near_misses_but_not_crossings():
    perimeter = 2 * np.pi * 40
    always = lambda pts: np.ones(len(pts), bool)
    laps = circle(10, n=4000)
    assert drawn_length(strokes_from(laps, always(laps))) < 1.2 * perimeter  # ten laps asked for, one drawn

    near = np.concatenate([circle(1, r=40.0), circle(1, r=40.3)])  # second ring 0.3 mm outside the first
    far = np.concatenate([circle(1, r=40.0), circle(1, r=42.0)])
    assert drawn_length(strokes_from(near, always(near), spacing=0.6)) < 1.2 * perimeter
    assert drawn_length(strokes_from(far, always(far), spacing=0.6)) > 1.9 * perimeter

    line = np.c_[np.linspace(0, 100, 50), np.linspace(0, 100, 50)]
    cross = np.concatenate([line, [[100, 0]], line[::-1] * [1, -1] + [0, 100]])  # an X drawn in one go
    kept = strokes_from(cross, always(cross))
    assert drawn_length(kept) > 0.97 * np.linalg.norm(np.diff(cross, axis=0), axis=1).sum()


def test_strokes_split_by_pen_and_fit_stays_on_the_page(tmp_path):
    pts = fit(circle(1), (np.array([60.0, 60.0]), np.array([140.0, 140.0])), (15, 15, 180, 267))
    assert pts.min() >= 15 - 1e-9 and pts[:, 0].max() <= 195 + 1e-9 and pts[:, 1].max() <= 282 + 1e-9
    on = np.arange(len(pts)) < len(pts) // 2
    strokes = strokes_from(pts, on)
    assert {pen for pen, _ in strokes} == {'on', 'off'}
    write_svg(strokes, tmp_path / 'a.svg', (210, 297))
    root = ET.parse(tmp_path / 'a.svg').getroot()
    assert root.get('width') == '210mm' and root.get('viewBox') == '0 0 210 297'
    assert len(root.findall('.//{http://www.w3.org/2000/svg}path')) == len(strokes)


def test_export_system_writes_every_plate(tmp_path):
    report = export_system('lorenz', {'free': ('hold', do_nothing)}, tmp_path, episode_steps=60)
    assert set(report) == {'lorenz_free', 'lorenz_triptych'}
    for stem, row in report.items():
        assert (tmp_path / f'{stem}.svg').exists() and (tmp_path / f'{stem}.png').exists()
        assert row['drawn_mm'] > 50
