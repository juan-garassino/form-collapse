# The parting, r03 / opus

**One line** is one place in the order of a sheaf of Lorenz starts, followed through time from left to right.
It climbs while its start circles the right wing of the attractor and sinks while it circles the left one. A start that alternates wings
for ever goes straight on. The white cells are the times when neighbours chose different wings.

All positions below are on the sheet, in mm from its left and top edges (r02's notes counted from the drawing frame, 15 mm less).

**Layers**
- red, held: `chaos.held` on the shortest left-right unstable orbit (period 1.5587, `orbit.npz`). Height = running sum of x.
  Push: 0.4 typically, 2.2 at most.
- black, free: `chaos.flow` from 56 starts, 29 on one side of the held one 0.0084 apart, 27 on the other 0.0028 apart. Same running sum,
  same scale. 30 of the 56 are drawn.

**Changed from r02, in the critic's order**
1. Lower edge. Two lines taken out of the braid, and the lines below red now leave a neighbour only when a white cell of at least 4 mm is
   about to open between them, waiting up to 2.2 time units for it (before: 1.2, at any near meeting). At x = 130 there are 5 black lines
   below red instead of 9. A line may only leave the line right beside it, so nothing crosses.
2. Right edge. Neighbours lean together and merge tangentially between x = 247 and 277: 18 merges, 13 ends instead of 35, red alone.
   **This closing is by hand; the system does not do it.** Real trajectories that have parted this way do not rejoin on cue. The merge
   places are a written list (`CLOSE`), and a line is moved by up to 5.8 mm for it. Red is not moved.
3. Just under red: one of the two parallel lines removed; the one left has a white cell between it and the next, then they merge.
4. Bottom right: the inner line of the last pair removed; the outer one closes the sheet alone.

No fix was refused. The outlines and the places of the big cells above red are kept; a few small partings there moved a little.

**Also by hand** (as in r02)
- When a line may show: the k-th only after t = 2.2 + ln(k) / 0.86, the shape of the system's exponential growth (measured exponent 0.90)
  but later than the true parting, which nearly all happens between t = 4 and 5 and would be a black knot.
- Where two free starts meet, their lines touch and part instead of crossing (heights sorted at each time), so a line can change start.
- Red's corridor: from about x = 115 to 155 the free lines give way; after that at least 4.4 mm stays clear on each side.
- Room for the pen: before the closing, a line sits typically 0.6 mm from its true height, 95% within 5.4 mm, 12.3 mm at worst.
- The clock: even until t = 9.5, then each moment takes more room, 7 times as much at the right edge, so every line eases to level.
- How many lines run on each side of red, which starts are drawn, and the start spacings.

**Balance**: the empty left third and one red wave against the delta. The large cells above red are answered by the single long low sweep at the
bottom. The one line that opens on the left is answered by the few that leave on the right.

**Weak points**: the closing gives up some truth ("part for ever") for a calm edge, and its forks can read as a tree diagram. The 13 ends still
stop on one vertical. The upper middle (x 190-205, y 45-60) keeps a ribbon of 6 near-parallel lines, now the densest place.

**Gate**: PASS, no crash ends. Crowding is 87 mm of 4.6 m of ink (r02: 44), nearly all where lines merge or part.

**Drafts**: `cuts*.png` which lines to leave out and how long to wait, `render1-3.png` full renders (1 had crossings, 2 had two loose ends;
3 is the final image), `check.py` and `measure.py` the numbers above.
