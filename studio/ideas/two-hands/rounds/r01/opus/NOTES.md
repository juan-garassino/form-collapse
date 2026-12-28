# Two hands, r01, opus

**One line is** one path of the Rossler system. Black: nobody touches it. Red: the same system, taken over by the trained agent.

**What happens.** All lines run side by side round the disc and are thrown up into the wing on the right. The ones thrown furthest
fall back deepest, beside the still point. There (and only there) the agent (`rossler_hold`) can catch them: the red lines wind into the
eye, a place the free lines never enter. The innermost black line starts beside the outer red one: it is what happens at the same place without the hand,
and the white crescent between them is what the push makes.

**Layers** (`compute.py` writes `lines.npz`; `piece.py` only draws)
- black: 26 free paths, one lap each, started evenly spaced (0.25) on the half plane y = 0, x < 0.
- red: 3 paths from just beyond the outer edge of the attractor (x = -9.17, -9.26, -9.365; the free system itself turns back near -9.1),
  one free lap, then the real policy with its own force limit, observation and time step, until they settle beside the fixed point.
- view: orthographic, azimuth -145, elevation 56, the sheet rolled by -72 degrees.

**By hand**
- Within the first and last 110 degrees of a lap a line is eased onto its neighbour, so one lap runs into the next with no seam.
- Where lines run together closer than 0.75 mm (red 0.5) the later one leans on its neighbour and ends 0.2 mm from it; the pen width closes that.
  Real crossings stay whole: the sheet of lines really folds over itself there.
- Two red lines stop a little before the centre, so that the eye does not clog.
- Camera, number of lines and the three red starts.

**Balance.** Wide wing on the right against the small dense eye on the left; red on the far outline against red in the eye;
the empty corners top right and bottom right are the quiet space.

**Weak points.** Small steps show at some joins when enlarged. The fold (top centre) is the busiest part. The size of the push is only
visible as the crescent, not along the whole red line. Two colours only.

**Tried and dropped** (quick sketches, not kept): time unrolled as handwriting that calms into a straight line (Chen, Rossler) or a coil (Lorenz).
Drafts: v1 to v6 in `drafts/`.
