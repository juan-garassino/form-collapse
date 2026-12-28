# Two hands, r03, opus

**One line is** one path of the Rossler system. All the black is a single path nobody touches; red is that same path on the lap where the trained agent takes hold of it.

**What happens.** The black path goes round nine laps, each at its own distance, thrown out into the wing and folded back. Its tenth and widest lap is red
from its start at the left edge. One red line sweeps round the whole form; at the shoulder of the wing the hand closes, at two moments a little apart, and
the line parts once into two. Both fall back side by side, enter the hole the free path never enters, and wind down as one double spiral to the still point.
The black line that leaves the red at the top of the wing and passes just outside the eye is what the path does without the hand.

**Layers**
- black: a closed, unstable periodic path of 10 laps (dx = -y - z, dy = x + 0.2 y, dz = 0.2 + z (x - 5.7)), chosen from its left/right sequence on the
  lap map (`map.npz`, from r02) for even spacing (`drafts/orbits.py`). `compute.py` integrates every lap in full; the laps meet to 0.00004.
- red: lap 10 of the same path, then `rossler_hold` with its real force limit, observation and time step, switched on 3.0 and 3.3 time units into the lap.
- view: orthographic, azimuth 229, elevation 62, sheet rolled by -62 degrees.

**By hand**
- The number of laps, the camera, the two moments, and where the two red lines stop, so that the pupil stays open.
- Where a path lies on another within 0.28 mm and 6 degrees it is drawn once and glides on and off over 16 mm. Where paths start as one (red and red, black and
  red) they are drawn as one until they are 0.6 mm apart. Everything else in black is the computed path, unbent.
- In the eye the red is smoothed over about half a control interval, because the push changes in jumps every 0.23 time units.

**Balance.** The wide wing on the right against the coiled red eye on the left; one red outline against the eye; the empty top right corner is the quiet space.

**The critic's four fixes**
1. Pinch: the camera turned 19 degrees, more than "a few". The crossings now spread over about 60 mm instead of meeting in one point, so the black star is gone.
   The bundle is still only about 4 mm deep at its narrowest (x 187, y 50 to 54), not the 6-8 mm asked. Turning further (azimuth 212, `drafts/v2`) opens it
   more, but then the second red line cuts across the first in the eye. The eye won. Heaviest 5 mm cell: 29 mm of ink, was 36 (limit 55).
2. Net: 10 laps instead of 15. The closest neighbours at the left edge are now about 2 mm apart.
3. Wing: both takeovers are now late, so the reds share one line to the shoulder and part once. The split at the bottom left of r02 is gone with this.
4. Eye: smoothing starts 0.6 time units earlier and the corner is gone. The moments 3.0 and 3.3 were chosen because the turns of the two lines then fall
   between each other: the second enters beside the first and they never cross.

**Weak points.** On the way back the two reds and the free black run about 1 mm apart for some 100 mm; from far away they read as a band. At the top of the wing
(x 185-200, y 50 mm) a few black laps still meet at shallow angles. The two takeovers are so close that they read as one event with two endings.
Crowding is 0.026 (limit 0.03).

Drafts: `v1` (azimuth 223, failed on crowding), `v2` (azimuth 212), `v3` (this one). `views*.png`, `eyes*.png` and `sheet.png` compare cameras and takeover moments.
