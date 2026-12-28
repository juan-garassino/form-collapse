"""Render one studio candidate to a plate: SVG, high-resolution PNG, G-code and stats.

    python scripts/studio_render.py studio/ideas/<slug>/rounds/r01/<line>/piece.py

``piece.py`` defines ``piece()`` returning ``{"layers": [...], "bounds": (x0, y0, x1, y1) or None}``, plus
optional ``"pens"`` and ``"strokes"`` limits when the style allows more than the usual 3 and 1500.
A layer is ``(label, colour, strokes)`` or ``(label, colour, strokes, spacing_mm)``; strokes are world
polylines (N x 2 arrays, any unit). Layers are drawn in order, one pen per colour. The kit in
``studio/kit`` is on the import path (``from page import *``).

Writes ``render.svg``, ``render.png``, ``plate.gcode`` and ``stats.json`` beside the piece (or into
``--out``). ``stats.json`` holds the fabrication gate (``studio/kit/gate.py``). Exit code 1 when
nothing was drawn, ink is off the page or more pens are used than allowed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "studio" / "kit")]

import gate as gate_mod  # noqa: E402
import page  # noqa: E402

PEN_DOWN, PEN_UP, FEED = "M3 S1000", "M5", 2200


def write_gcode(svg: Path, out: Path) -> None:
    """G-code in mm, origin bottom-left, one block per pen layer (same M3/M5 pen convention as the package)."""
    lines = ["G21", "G90", PEN_UP]
    for label, colour, strokes in gate_mod.read(svg):
        if not strokes:
            continue
        lines.append(f"; pen: {label} ({colour})")
        for q in strokes:
            lines.append(f"G0 X{q[0][0]:.2f} Y{gate_mod.H - q[0][1]:.2f}")
            lines.append(PEN_DOWN)
            lines += [f"G1 X{x:.2f} Y{gate_mod.H - y:.2f} F{FEED}" for x, y in q[1:]]
            lines.append(PEN_UP)
    lines.append("G0 X0 Y0")
    out.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("piece", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dpi", type=int, default=230)
    args = ap.parse_args()
    out = args.out or args.piece.parent
    spec = importlib.util.spec_from_file_location("studio_piece", args.piece)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.piece()
    layers = [layer for layer in result["layers"] if len(layer[2])]
    if not layers:
        print("nothing drawn", file=sys.stderr)
        return 1
    page.finish("render", layers, out, bounds=result.get("bounds"), dpi=args.dpi)
    limits = {k: result[k] for k in ("pens", "strokes") if k in result}  # a style may allow more of these two
    stats = gate_mod.gate(out / "render.svg", limits)
    write_gcode(out / "render.svg", out / "plate.gcode")
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return 0 if stats["on_page"] and stats["pens"] <= limits.get("pens", gate_mod.LIMITS["pens"]) else 1


if __name__ == "__main__":
    sys.exit(main())
