# Three bodies, r01 opus

**What one line is.** The path of one star, pulled only by the other two, from the moment it enters the sheet to the moment it leaves it.

**The picture.** Eleven runs of the same three equal stars, each started a little differently. The stars come in from both sides, turn round each
other in a loose figure of eight, and fan out off the page. Neighbouring starts lie side by side, so each star draws a ribbon.

**Layers**
- Black, first star: comes in from the right, loops round the left side and leaves to the right. Its eleven loops slide into a shell.
- Red, second star: crosses from left to right, dipping under the centre and rising over the right half.
- Blue, third star: crosses from left to right the other way round, over the centre and then under. It mirrors red.

**Simulation.** `sim.py`, `simulate.py` -> `paths.npz`. Planar, equal masses, G = 1, DOP853, tolerance 1e-11, run both ways in time.
Starts are u + s d + s^2 e, for 11 equal steps of s from -0.38 to 0.46 (`start.npz`).
- Known value: the published figure-eight start returns to itself after the published period 6.32591398 to within 4e-8.
- Largest energy drift over the drawn runs: 6e-11.

**By hand, or chosen**
- The start u began as a point on the figure eight, sped up and nudged, picked by eye from about 90 previewed out of 7500 random ones.
- d and e were tuned by a search that opens the pinches between lines. This changes which starts are drawn, never a path.
- The number of runs, the range of s and the window (centre -0.38, 0; half width 2.06) are chosen. No path is bent, merged or faded.

**Balance.** The black shell sits left of centre; its wings open to the right. The red and blue fans carry the left side and braid through
the shell. Quiet: above the shell on the left, and below it on the left.

**Gate.** PASS: crowded share 2.8% (limit 3%), hotspot 42 mm, 33 strokes. `crash_ends` 2: a blue and a red path cross exactly
where both leave the sheet at the right margin (282, 134 mm). It is a true crossing at the page edge, not a stop.

**Weak points**
- The held dance is not drawn: the closed figure eight is only the ancestor of these starts, its shape loosely visible in the middle.
- The sheet shows spreading, not wild unpredictability: the family stays smooth while it is on the page. Total energy is slightly negative,
  so the stars leave the page, but not all three can part for ever.
- The left edge of the black shell is still the tightest place.

**Other sketches (drafts/).** Eight opening into a chosen start (`sk.png`, rows 2 and 3): lines stopped in mid-air. Braid in space and time
(`sk.png`, last row): a scribble after one turn. Earlier renders: v1 (15 runs, bolder but too crowded), v2 (13), v3 (12), v4 = final.
