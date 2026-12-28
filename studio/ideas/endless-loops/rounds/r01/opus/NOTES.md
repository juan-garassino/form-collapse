# Endless loops, r01, opus

**One line is** one unstable periodic orbit of Lorenz: a perfectly closed path the chaos passes near but never stays on.
The only open line is the red spiral: the free system unwinding until control catches it.

## Layers
- **Black, 6 closed strokes**: orbits with turn words LLLLR, LLLRRR, LRR, LLRRR, LRRR, LLRR (outside to inside), found with
  `chaos.near_returns` + `chaos.upo` (`find_orbits.py`, `find_more.py`, saved in `orbits.npz`; each closes to about 1e-12).
- **Red, 2 strokes**: the chosen loop LR, the simplest orbit; and one trajectory that starts beside the still point of its lobe
  (`chaos.flow`), unwinds by itself, and is caught by `chaos.held` in the last turns (`find_catch.py`, `catch.npz`).
  The largest push is about 1.9, against a mean speed of about 107 along the loop: roughly 2%.

## By hand (not physics)
- The spiral layout. Each loop is a true projection of its orbit, but drawn 0.8x the one before, turned about 60 degrees and seen
  from a slightly turned camera. Sizes and places are composition; the loops do not sit like this in the attractor.
- The order, view and pivot came from a numerical search (scripts in `drafts/`) that rewarded: neighbours link once, others never touch.
- Some orbits use the mirror image that the symmetry (x, y) -> (-x, -y) of Lorenz allows.
- The spiral starts 9 mm from the still point (closer, turns are too tight for the pen). Its last 36 mm are eased onto the red loop
  so that the two lines join tangentially: that short piece is drawn, not simulated.

## Balance
The heavy red disc, low left, against the long light black chain that rises, falls and curls inward. Quiet space: inside the curl,
and the lower middle. The red loop's empty lobe reaches into the first black loop and ties the colours together.

## Weak points
Red stays on the left; the black chain is light from far away; the two loops at the right edge overlap the most.

## Drafts
`render_1` chosen loop in the middle, no spiral; `render_2` spirals in both its lobes (failed: crowded); `render_3` chosen loop
moved to the head; `render_4` a catch with visible kinks.
