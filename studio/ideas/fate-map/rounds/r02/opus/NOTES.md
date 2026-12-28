# FATE MAP, r02 / opus

**One line** joins all the starting points that end equally far from home.

## What it is
- The page is a window (tilted 76 degrees, 0.15 system units per mm) on the upright plane through both eyes of the Lorenz system.
  Every grid point is a start, run for T = 1.42 with `chaos.step`; its fate is its distance from home (one eye) at the end.
- The push is `5 * (home - p) * exp(-|p - home|^2 / 4.4^2)`: it acts only close to home.
- The empty island is the push: 7463 mm2 of starts end within 0.12 of home; with the push off, 2 mm2 do.
- The drawing is the level lines of one field, so no line crosses or runs into another. All 44 lines are closed loops.

## Layers
- Red: ends near home (below 10): the nine rings of the island, and two small loops at the left, starts that come near from far away.
- Black: ends between (10 to 18).
- Blue: ends far away (above 18).

## What changed from r01
- Island about 100 x 81 mm inside its first ring. The window is turned and moved, so the other eye is no longer a second round form: it is the blue
  fold that wraps the island from the left and below, and the lobes that die out at the left edge.
- No frame. Towards the edge a start is known less well (blur 4 mm in the middle, 11.5 mm at the edge), then not at all: the map fades to one value
  and every line turns back by itself. Nothing is clipped.
- Fold tips are widened by letting the whole map round itself (mean-curvature flow, 2.5 mm2). Lines still cannot cross.
- The lower right is now a few long, even lines.

## By hand (not Lorenz)
- Window, tilt, T, strength and reach of the push, pen changes, level spacing (every 1.4 from 2.6, plus 0.12, 0.45, 1.3).
- The fading, its rounded shape, and the value it fades to (10; the real average on this page is 15.3). So the outer black rings show where
  knowledge stops, not where the system changes. With 10 they nest; with 15 they made notches.
- The blurring and rounding: the real map has far thinner folds. Loops shorter than 30 mm are left out.

## Balance
The big empty island, right of centre, against the tight blue fold at its left. The two red loops answer the red rings. Wide black lines on the
right give the fold room.

## Drafts
explore1 to explore4: windows, times and edges. d1: smaller, no red at the left. d2: larger, but one line left the frame and tips were pinched.
d3: tips rounded, one red loop. Final: levels shifted, both red loops back.

## Weak points
The outline is close to an oval, so the corners are empty and the whole can read as a cell or an agate. The other eye fades out before the edge; it does
not run off the page. A small bend remains in one black line at the foot, right of centre.
