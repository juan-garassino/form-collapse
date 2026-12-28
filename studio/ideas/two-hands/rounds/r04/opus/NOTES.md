# Two hands, r04, opus

**One line is** one path of the Rossler system. All the black is a single line, 26 laps long, that nobody touches; red is its outermost lap,
the one on which the trained agent takes hold.

**What happens.** The black line fills the disc, lap beside lap, is thrown up into the wing on the right and folds back over itself. At the left edge its
widest lap turns red, sweeps once round the whole form, turns at the tip of the wing and falls through the fold. The hand closes on the way down. The black line
that leaves the red above the eye is what the path does without the hand: it goes on round and feeds the next 25 laps. The red drops inside, into the hole the
black never fills, and winds down to the still point. In the eye it parts once into two: the same catch, made 0.2 time units earlier.

**Layers** (`compute.py` writes `lines.npz`; `piece.py` only draws)
- black: 26 laps of dx = -y - z, dy = x + 0.2 y, dz = 0.2 + z (x - 5.7), each integrated in full, joined into one closed line (see "By hand").
- red: the outermost lap, then `rossler_hold` with its real force limit, observation and time step, switched on 3.55 and 3.35 time units into the lap.
- view: orthographic, azimuth 180, elevation 46, sheet rolled by -71 degrees. From here the crossings spread over the whole upper side.

**Checked**
- One-loop unstable orbit: period 5.88109; the published value, quoted from memory, is 5.88108.
- The outer lap after 5 time units agrees with an independent integrator (DOP853) to 2e-9. The still point agrees with its closed form.

**By hand**
- The black is close to, but not exactly, a solution. An exact closed path of 26 laps has uneven gaps (that was the bunching of r02 and r03). Here the laps
  are put at smoothly graded distances, and `drafts/cycle2.py` finds the order in which each lap lands almost on the place of the next (its result
  `ord26_3.2.npz` is `order.npz`). What is still missing is bent in along the lap: 0.8 mm on average and 1.7 mm at most on the sheet.
- The grading (gaps about three times wider inside than outside), a slightly wider gap under the red outline, the camera, the two takeover moments, and where
  the two red ends stop, so that the pupil stays open.
- Lines that start as one are drawn as one until there is room: black leaves red at 0.6 mm (slides off over 45 mm), the second red leaves the first at
  1.5 mm (over 70 mm). The second catch is therefore not drawn before the eye.
- In the eye the red is smoothed over about half a control interval, because the push changes in jumps every 0.23 time units.

**Balance.** The wide open wing on the right against the small coiled red eye on the left; one thin red outline against the eye; the empty lower right corner
is the quiet space.

**Changed.** From r01: the body and its tone, but 3 strokes instead of 49 and no sawn ends. From r03: one unbroken line and one red outline. New: the camera is
turned 49 degrees from r03, so there is no pinch and no star; the lap spacing is graded.

**Gate.** PASS: crowded 0.028 (limit 0.03), hotspot 30 mm (limit 55), 3 strokes, 2 pens, crash_ends 0. The 6 open ends are: the colour change at the left edge (2), the
black and the second red sliding off (2), and the two red ends in the pupil (2).

**Weak points.** Where the red enters the eye it crosses its own first turns, and the black crosses them too, at shallow angles; a camera that avoids this (azimuth 215 or more)
closes the fold into a dark band. Along the top edge of the wing laps meet at shallow angles; that is most of the crowding. The eye is a little more open than in r01.
The push itself shows only as the gap between black and red.

Drafts: `v1` (two red lines side by side, failed on crowding), `v2` (one red line, wing spacing evened out, still over), `v3` (denser eye, but black left the red too late),
`v4` (this eye, just at the limit), `v5` (this one). `views*.png` and `eyes*.png` compare cameras and takeover moments.
