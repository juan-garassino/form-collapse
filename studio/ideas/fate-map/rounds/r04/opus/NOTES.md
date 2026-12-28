# FATE MAP, r04 / opus (from r01)

**One line** joins all the starting points that end equally far from home.

## What it is
- The page is a window (turned 42 degrees, 0.175 system units per mm) on the upright plane through both eyes of the Lorenz system. Every
  grid point is a start, run for T = 1.5 (`simulate.py`, saved in `fate.npz`). Its fate is its distance from home (one eye) at the end.
- The push is `5.5 * (home - p) * exp(-|p - home|^2 / 4.8^2)`: it acts only close to home.
- The empty island is the push: about 8300 mm2 of starts end within 0.12 of home; with the push off, 1 mm2 does.
- Everything drawn is a level line of that one map. No crossings, no fade, no frame: 13 closed loops, and every other line leaves the page.

## Layers (all from the same map)
- Red: ends near home (below 7.5). Seven rings, and the wedge at the left edge: starts that arrive there from far away.
- Black: ends between (7.5 to 18.5).
- Blue: ends far away (above 18.5).

## What changed from r01
1. Island: 87 x 92 mm inside its first ring (r01: about 57 x 64); 106 x 113 mm with its red rings. Closer window, slightly stronger and wider push.
2. Second eye: the window is turned, so the eye sits in the upper left corner and runs off the page as a set of folds. No second round form.
3. Lower right: long lines that follow the island's curve and leave the page.
Fold tips: the whole map rounds itself a little (mean-curvature flow, 5 mm2).

## Checks
- Fate of 300 random page points against a separate solver (scipy DOP853, tolerance 1e-11): median error 0.0001, largest 0.044; lines are 1.6 apart.
- Free system, known values: volumes shrink at -13.6667 to -13.6666 (known -41/3); a start beside home leaves at rate 0.09396 (cubic root: 0.09396).
- Smallest gap between two lines 0.55 mm. No line stops inside the page; the 166 open ends are all at the page edge.

## By hand (not Lorenz)
- Window, turn, T, strength and reach of the push, pen changes, level spacing (every 1.6 from 2.6, plus 0.12, 0.45, 1.3 inside the island).
- The blur (3.6 mm) and the rounding. The real map has far thinner folds; the pen could not draw them.
- Half-step lines: a level halfway between two others is drawn, whole, only if it stays 1.5 mm from every other line and runs off the page. Only the
  lower right corner has that room (two lines, 22.6 and 24.2), so the lines there are closer than the even steps would give.
- Left out: loops shorter than 45 mm (such as a small bean above the island), and lines that show less than 9 mm at the edge.

## Balance
The big empty island, a little right of centre, against the folded eye in the upper left. The red wedge at the left answers the red rings. The black
diagonal parts the two. The open lane and long lines at the right are the quiet side.

## Drafts
explore1 to explore4: times, pushes, windows, level offsets. d1: wide gaps in the corner, one kinked black line left of the island. d2: moved, half steps;
a lone black needle at the right and specks at the top edge. d3: those gone, tips rounder; a bean and a corner stub left. d4 = final.

## Weak points
Spacing in the right part is not perfectly even: a tight band, then a 12 mm lane with one hairpin, then the corner lines. A few tips in the narrow band right of the
island are still slim. The lines end on a straight page edge, as in Lensed Sky.
