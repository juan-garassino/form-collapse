# BILLIARD, r01 / opus

**One line** is a ball rolling straight on an oval table until something turns it.

## What it is
One oval table (258 x 170 mm, tilted 12 degrees) with a round stone in it (radius 25 mm). `sim.py` computes every bounce in closed form.
- **Black: the ball that never meets the stone.** One closed path of 61 bounces in 13 turns. It never enters the inner oval, and the
  smooth inner line is that hidden curve, which every one of its chords touches.
- **Red: 41 neighbours** rolling side by side in the same direction from the wall to the stone.
- **Blue: the same balls after the touch**, up to the next wall. Parallel before, spread over 272 degrees after.
- The stone is not drawn: its edge is where red turns blue. The wall is not drawn either: it is where the lines turn or stop.

## Checks
- Turns per bounce: 13/61 = 0.21311475409836 in the simulation; the elliptic-integral formula gives the same to 13 digits.
- The path closes within 1e-12 mm. The product of the ball's angular momenta about the two foci stays at 3254.631 over 2000 bounces (spread 1e-10).

## By hand
- Table, tilt, stone, direction and number of the red balls, which closed path is drawn.
- **Not exact:** near the hidden curve the chords would lie on top of each other. There each black chord glides (6 mm each side of the crossing) into
  the third next one, and the hidden curve is drawn once. So a black pen stroke changes ball leg near the inner oval; the outer parts are exact chords.
- Six balls hit almost head-on and roll back inside their own beam (within 16 degrees). Their way back is not drawn; it would only darken the beam.

## Balance
The dense red beam, lower left, against the empty stone and its shadow, upper right. The blue fan opens the left; the black ring holds it all.

## Gate
PASS: crowded 2.9% (limit 3%, tight), hotspot 44 mm, 138 strokes, 3 pens. `crash_ends` 68, none black: 63 are on the edge of the stone, where a ball changes
pen as it turns; 5 are balls that stop at the wall where a black chord happens to pass.

## Drafts
`sk.png`: four ideas (two orders in one oval, tilted oval with a beam, three-stone pinball, cropped oval). `sk2`, `sk3`: beam and stone positions; more bounces
after the stone turned the burst into a tangle, so it stops at the first wall. `render-1`: chords broken into dashes at the hidden curve. `render-2`: too crowded.
`render-3`: small burrs there. `render-4`: kinks there. Final: glides.

## Weak points
- One touch shows the parting, not the endless wandering after it.
- Red and blue ends poke out between the black corners.
- An oval ring of chords is close to string art; the stone and the burst carry the sheet.
