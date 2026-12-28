# STIRRED INK, r01 / opus

**One line** is a thread of fluid: everything on it was laid down together before two stirrers took three turns each.

**Idea.** Three round pools lie in banded water. Two sit on the calm points of the stirring and come out as they went in. The third sits on
the one point between them that tears, and is pulled into a single long ribbon that wraps both.

## Layers
- **Red, calm pools:** 13 closed curves that one round of stirring maps onto themselves (each is the orbit of one point over 4000 rounds,
  fitted with a smooth closed curve; largest misfit 0.16 mm). They are the islands that this choice of stirring saves: the control.
- **Black, torn pool:** 5 circles (largest radius 30 mm) around the tearing point, carried by the exact map. Not smoothed.
- **Blue, water:** level lines of the band field, straight far away and parted around the three pools before stirring, then carried by the exact map.

## Simulation (`sim.py`, checks in `check.py`)
Aref's blinking vortex on the open plane, with a softened core: a stirrer turns the fluid at distance r by th / (1 + (r/core)^2).
Not the original point vortex, whose centre winds without limit and cannot be drawn.
- Ribbon area 2827.43 mm2 against pi 30^2 = 2827.43; its outline grew from 188 to 608 mm.
- Exact map against numerical integration of the equation of motion, 40 points, three rounds: largest difference 4e-9 mm.
- Turning per round near the calm points, from the trace of the map and counted on a 3000-round orbit: 65.77 / 65.78 and 82.31 / 82.31 degrees.
- The tearing point stretches by 1.95 per round.
- No published number was compared: the softened core has no table to compare with.

## By hand
- Place, strength and core of the stirrers, slightly unequal, so one calm pool is large and the other small.
- Three rounds; pool sizes; ring radii.
- Band direction (65 degrees): it gives the small calm pool and the torn pool the same band value, so no band is squeezed between them.
- Bands are counted outwards from the torn pool, every 5.4 mm, with 6.3 mm left free on each side of it.
- The water is blurred by 2.2 mm after stirring, fading out next to the pools (diffusion in spirit, not simulated). This removes small hooks,
  so blue lines are threads of slightly diffused dye, not exact material lines.

## Balance
The large red eye low right against the small one high left; the dark ribbon is the one gesture and ties them. Wide water top right and
bottom left answers the tight bands beside the ribbon. Quiet spaces: under the small eye and above the large one.

## Gate
PASS: crowded 0, hotspot 35 mm, 68 strokes, 3 pens, crash_ends 0. The 100 open ends are bands leaving the page.

## Weak points
- The blue band between the ribbon and the large eye still ends in a slightly pointed turn (lower left of the eye).
- Blue is most of the sheet; red only lives in the eyes.
- The innermost black ring closes in needle tips.

## Drafts
`sheet1` bands only, `sheet2` drops on calm and tearing points, `sheet3`/`sheet4` S-ribbon trials; `v1` to `v5` full renders (v5 is final).
