# Flame Front, r01 / opus

**One line** joins every place and moment where the burning front had the same slope.

**The sheet.** The front is a closed ring, so the periodic direction of the Kuramoto-Sivashinsky equation is the angle round the eye, and time
is the distance to the eye: the page edge is the beginning, the eye is the end. Outside, eight or so cells split, wander and merge freely.
From 92 mm inwards a feedback `-g (u - wave)` is switched on (full at 66 mm). The threads fall into eight equal arms and wind into the eye.
The wave asked for is the equation's own steady 8-cell solution plus a mean flow c = 0.44, which makes it travel and gives the spiral. The push
rises while it captures the front (rms 0.27, against 1.2 for the slope itself) and drops to 0.03 once the front is held.
In the last part the feedback asks for a smaller and smaller wave, so the lines close by themselves and the front goes flat: the empty eye.
Keeping it flat is no longer a free solution: the push rises again there (rms about 0.16).

**Layers** (all level lines of the same simulated slope u, measured from the held mean 0.44)
- blue: u below it by 0.97, 1.52, 2.02, 2.50 (the front leans back)
- black: u within 0.33 of it on either side (nearly level); it draws the crests and the steep seams between cells
- red: u above it by 0.97, 1.52, 2.02, 2.50 (leans forward)

**Checks** (`python sim.py check`): 3-cell steady state at L = 22 has energy 1.5876, published 1.5876 (E3; Cvitanovic, Davidchack, Siminos 2010, quoted
from memory); largest Lyapunov exponent at L = 22 is 0.0485, published 0.048. The checks cover the solver and the wave, not the page mapping.

**By hand:** the position of the eye; how time is spread along the radius (slower near the eye, so the arms arrive almost tangent, like an iris);
the radii where the hold begins, is full and lets the wave fade; feedback strength; the wave's speed; the slope levels; loops under 13 mm are left
out; the starting noise (seed 4 of 12, for the arm that opens to the right). No line was moved or cut except at the page margin.

**Balance:** the dense wheel sits left of centre with a quiet eye; the wide open curves on the right, and the long sweep that rises at the far right
edge, answer it. Small cells near the middle, large ones at the edge.

**Sketches** (`drafts/sketch1.png`): straight sheet of space against time (half the page became plain stripes); this ring; successive outlines
of a growing flame (read as offsets of one line). Drafts v1 to v4 keep the earlier renders; v3 failed the crowding check.

**Weak points:** the wheel is so regular that the capture reads as a pinwheel or galaxy before a flame. The small black tips round the eye are still
a little claw-like. Blue outweighs red in the outer field, because levels are measured from 0.44 while the free front averages 0.
