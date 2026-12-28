# Two hands, r02, opus

**One line is** one path of the Rossler system. All the black is a single path nobody touches; red is that same path on the lap where the trained agent takes hold of it.

**What happens.** The black path goes round 14 laps, each at its own distance, thrown out into the wing and folded back through one crossing point.
On its 15th, outermost lap it turns red. The hand closes on it at two different moments: early (bottom left, where the red line splits in two) and late
(at the top of the wing). The early one is pushed a little further out, so it falls back deeper. Both cross the folded sheet, enter the hole the
free path never enters, and wind down beside the still point. The black line that leaves the red above the eye is what the path does without the hand.

**Layers**
- black: a closed, unstable periodic path of 15 laps (dx = -y - z, dy = x + 0.2 y, dz = 0.2 + z (x - 5.7)). It was found from its left/right sequence
  on the lap map (`map.npz`) as the one of 51 that shares the disc out most evenly. `compute.py` integrates every lap in full; the laps meet to 0.00004.
- red: lap 15 of the same path, then `rossler_hold` with its real force limit, observation and time step, switched on 1.6 and 3.45 time units into the lap.
  Red begins at the start of that lap, before the hand closes: it marks the lap that will be caught.
- view: orthographic, azimuth 248, elevation 63, sheet rolled by -61 degrees. From here the fold closes to almost one point.

**By hand**
- Number of laps, camera, the two moments, and where the two red lines stop, so that the pupil stays open.
- Where a path lies on another within 0.28 mm and 6 degrees it is drawn once and glides on and off over 16 mm. The first black stretch keeps 0.6 mm from the red
  and leaves it the same way. Everything else is the computed path, unbent.
- In the eye the red is smoothed over about half a control interval, because the push changes in jumps every 0.23 time units.

**Balance.** The wide wing on the right against the coiled red eye on the left; one red outline against the eye; the empty top right corner is the quiet space.

**Changed from r01.** One black path instead of 26 separate ones, so there are no joins between laps; 15 laps instead of 29 lines; 6 strokes instead of 49;
the fold is a clean weave through one point; the takeover is a visible split.

**Weak points.** The black still crosses itself left of the pinch: a fold cannot be drawn whole without that. The pinch is the densest spot (36 mm of ink in a
5 mm cell, limit 55). Crowding is 0.028, still close to the limit of 0.03: it comes from the shallow splits and merges. The red pair runs very close at the top
of the wing. The eye is less dense than in r01.

Drafts: `drafts/v1` to `v5`. `drafts/search.py` (section points) then `drafts/upo.py` (writes `drafts/map.npz`, moved up here) made the lap map; `compute.py` made `lines.npz`.
