# FATE MAP, r01 / opus

**One line** joins all the starting points that end equally far from home.

## What it is
- The page is a window (27 degrees tilted, 0.206 system units per mm) on the upright plane through both eyes of the Lorenz system.
  Every point of the grid is a start, run for T = 1.5 with `chaos.step`.
- The fate is one number: the distance from home (the right eye, a fixed point the free system always leaves) when time is up.
  The drawing is the level lines of that single field, nothing else, so no line can cross or run into another.
- The push is `5 * (home - p) * exp(-|p - home|^2 / 4.2^2)`: it acts only close to home.
- The white island is the push. Around the right eye, 3806 mm2 of starts end within 0.12 of home; with the push off, 1 mm2 does.

## Layers
- Red: ends near home (below 7.5): six rings round the island, and strips at the left edge and the foot, starts that arrive there from far away.
- Black: ends between (7.5 to 18.5).
- Blue: ends far away (above 18.5), mostly on the other wing.

## By hand
- Window, tilt, T, strength and reach of the push, pen changes.
- Levels are every 1.6 from 2.9, plus three inside the island (0.12, 0.45, 1.3). The 2.9 keeps lines clear of the passes where two would nearly touch.
- The map is smoothed by 3.8 mm: a start is only known that well, so its fate is an average. The real map has far thinner folds; the pen could not
  draw them. Loops shorter than 14 mm are left out.

## Balance
The empty island, upper right, against the folded eye, lower left; the black diagonal parts them. Open blue corner lower right against the
tight bands upper left. Red sits in the island, the left corners and the foot.

## Drafts
Sketches (not kept): level plane z = 27, and final x instead of distance; both had no island with rings. d1: smaller, less tilted. d2: larger, pen lifted at the
tips of folds. d3: that fixed, but two lines nearly touched under the island. Final: levels shifted.

## Weak points
Two eyes side by side still hint at the familiar butterfly. The lower right is loose. Some fold tips are narrow, and lines stop at the frame.
