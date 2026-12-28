# The parting, r02 / opus

**One line** is one place in the order of a sheaf of Lorenz starts, followed through time from left to right.
It climbs while its start circles the right wing of the attractor and sinks while it circles the left one. A start that alternates wings
for ever goes straight on. The white cells are the times when neighbours chose different wings.

**Layers**
- red, held: `chaos.held` on the shortest left-right unstable orbit (period 1.5587, `orbit.npz`). Height = running sum of x.
  The push is small: 0.4 typically, 2.2 at most.
- black, free: `chaos.flow` from 56 starts, 29 on one side of the held one 0.0084 apart, 27 on the other 0.0028 apart (the attractor is about
  37 wide). Same running sum, same scale. 34 of the 56 are drawn.

**Changed from r01**
- Red runs in its own white corridor. From x = 100 to 140 mm the free lines give way until at least 4.7 mm is clear on each side; nothing
  leaves the red line after that. The corridor's walls follow only 30% of its wave, so the neighbours do not copy it.
- 34 free lines instead of 60. Left out: again and again, the line whose wider side was narrowest, so what stays mostly borders a cell.
- Room between lines is a soft push that grows as they close in, so ribbons swell and shrink instead of repeating one distance.
- Unequal start spacing, 3 to 1 on the two sides: big early cells above, a long narrow braid below that opens late.
- The right end: time is stretched there. Even until t = 9.5, then each moment takes more and more room, 7 times as much at the edge.
  Every line, red too, eases to within about 5 degrees of level, so the field leaves together. Nothing is bent for this; only the clock changes.

**How the true parting was spread along the page (not raw data)**
- The whole true sheaf is 1 mm wide at x = 37 mm, 5 mm at 64, 20 mm at 95, 60 mm at 120. It does not open one line at a time: the true
  lines cross and recross, and nearly all of them part between about t = 4 and 5, which would be a black knot.
- Here line k may show only after t = 2.2 + ln(k) / 0.86, and leaves a neighbour at a near meeting soon after. Drawn: 2 lines at x = 69,
  5 at 87, 10 at 105, 20 at 123, all 35 by 150. The shape of that law, exponential growth, is the system's (measured exponent 0.90);
  the start time, the rate 0.86 and the order are drawing decisions. Before its moment a line is simply not drawn.
- So the first black line (x = 57) leaves a little after the true sheaf is already a few mm wide, and the last ones leave about 2.5 time units
  after the true lines have separated.

**Also by hand**
- Where two free starts meet, their lines touch and part instead of crossing (heights sorted at each time), so a line can change start.
- Giving way: more than about one turn after it leaves, a line sits typically 0.8 mm from its true height, 95% within 6.3 mm, 12.4 mm at
  worst (beside the corridor).
- How many lines run above and below red is fixed at the median. The red line runs alone for 0.8 time units before the others are let go.
- The start spacings were picked from about 900 tried at random, for uneven sides, no lone far line, and a fit to the sheet.

**Balance**: the empty left third and one red wave against the delta; red sits above the middle, so the long low sweep of the bottom pair is
answered by the larger, looser cells at the top. The calm right end answers the calm left.

**Weak points**: the lower edge between x = 105 and 135 mm is the tightest place (many lines leave there; the gate's 44 mm of crowding is mostly at such
partings). The two walls just under red are still nearly parallel. All lines stop on one vertical: level, but still a straight edge.

**Drafts**: `scan*.png` start spacings and endings tried (a curved front was one, it still read as a cut), `render1-3.png` full renders.
