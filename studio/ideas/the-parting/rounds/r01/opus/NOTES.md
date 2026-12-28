# The parting, r01 / opus

**One line** is one place in a sheaf of sixty Lorenz starts, followed through time (11 time units, left to right).
It climbs while its start circles the right wing of the attractor and sinks while it circles the left one.
A start that alternates wings for ever goes straight on. The white cells are the times when neighbours chose different wings.

**Layers**
- red, held: `chaos.held` on the shortest left-right unstable orbit (period 1.5587, found by `chaos.upo`, saved in `orbit.npz`).
  Height = running sum of x. The push is small: about 0.4 typically, 2.2 at most, against a mean flow speed of about 107.
- black, free: `chaos.flow` from sixty starts, thirty on each side of the held one, 0.0032 apart (the attractor is about 37 wide). Same running sum.

**By hand (what is not raw trajectory)**
- Where two free starts meet, their lines touch and part instead of crossing (heights sorted at each time). Without the spacing below, the ink is the same.
- Lines keep about 1.1 mm of room, the held one 2 mm. The free lines give way, the held one never moves. Once open, a line sits typically 1 mm
  from its true height, 95% within 7 mm, 13 mm at worst (in the thick ribbons beside the red). The number of lines above and below the red is fixed at its median.
- When a line becomes visible: the raw starts all part within about one turn, which would be a black knot. Here the k-th line may show at
  2.2 + ln(k) / 0.906, so the count grows as exp(lambda t), then it leaves its neighbour at the next near meeting (within 1.2 time units).
  The growth rate is the system's; the staggering is a drawing decision. No visible line ever goes back.
- Start spacing 0.0032 was picked from twelve tried, for the evenness of the cells and because every line stays on the sheet.

**Balance**: the empty left third with one red wave against the full delta on the right; two long single lines, top and bottom, hold the corners;
large open cells outside against closer ribbons near the held line.

**Tried first**: stacked true distances (clean, but looks like an audio waveform); paths steered by x (curls, tangled); starts at geometric
distances (all the ink in the middle). See `drafts/`.

**Weak points**: red is one 0.3 mm line and gets quieter in the right half; the ribbons just below it are the most regular part.
