# Stretch and fold, r01, opus

**One line** is one trajectory lying in the Rossler sheet. Its colour says how many laps in a row it is lifted over the fold before it goes under.

## Idea
The whole Rossler band as one piece of cloth, turned on its side: it runs round the eye, is lifted out to the point on the left, folds, comes back
over itself with its lines about twice as far apart, and flows into its own beginning. There is no cut: the folded sheet becomes the next sheet.

## What each layer is
All lines come from `chaos.flow("rossler")` (a = b = 0.2, c = 5.7), started on the half-plane at 200 degrees between the radii 2.66 and 9.13, an
interval that the one-lap map f carries into itself (crease at 5.81). Radii are followed through f from lap to lap, so one line may go round several times.
- red: lifted over the fold once at most
- blue: twice in a row
- black: three times or more; it includes the lap that returns exactly to itself (radius 7.235 = f(7.235)), the one closed line

## By hand
- The view (azimuth 200, elevation 50, rolled 90 degrees), the scale, the place on the page, and 44 lines at an even pitch at the start.
- Stretching halves the number of lines each lap. Returning lines are led at most 0.6 mm to the nearest starting line; new lines leave a neighbour
  and part from it by up to 1.5 mm, over the upper right of the ring. In those stretches a line is near a trajectory, not exactly one.
- The two layers after the fold are really almost in contact; which one is on top is decided by a small shift in depth, never in position.
- 2.1 mm of clear air where the sheet passes behind itself, so no line touches the edge in front of it.
- A line within 0.35 mm of one already drawn is lifted, which gives the ends along the lower edge.

## Balance
The long empty point on the left against the heavy ring on the right; close lines round the eye against the open ones after the fold; the empty eye and
the two blank corners on the left are the quiet places.

## Other compositions tried (drafts/sketch)
The shell seen from the front of the fold (b.png), and the upright mantle cropped at the top (d.png). The lying form keeps the whole gesture on the page.

## Known faults
- Three breaks of about 0.4 mm where strokes meet end to end: page mm (142.4, 74.9), (247.9, 95.3), (234.6, 87.2).
- The lower left edge is made of overlapping line ends and looks a little frayed close up.
- The comb of about 35 ends along the clear air is a real occlusion, but it can read as trimmed lines.
- New lines start in a loose cluster at the upper right, with uneven spacing there.
