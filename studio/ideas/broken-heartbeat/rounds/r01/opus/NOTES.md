# Broken Heartbeat, r01, opus

**One line** joins all points of the tissue that are at the same strength of the beat at one instant.

**Concept.** The same medium fills the whole sheet. On the left it is free, and its spiral waves break into fragments. On the right a push holds it, and one great whirl keeps a steady beat. A half-formed whirl between them is the passage.

**Function.** Complex Ginzburg-Landau equation, b = -0.5, c = 1.5, on a 144 x 97 tissue (`sim.py`, about 1 min). The control is a term in the equation: every cell in a soft disc is pushed toward the mean of its neighbours, gain 4, zero outside. The sheet shows Re A at t = 160.

**Layers** (all level lines of that one field, step 0.12)
- black: the front, |Re A| < 0.33
- red: contracted, Re A > 0.33
- blue: resting, Re A < -0.33

At a whirl's centre the drawn value passes smoothly through zero, so the lines turn round the core and never meet in a knot.

**Checks** (`check.py`)
- Plane wave against the exact dispersion law: frequency 1.4125 / 1.4123 without the push, 1.1506 / 1.1491 with it; amplitude within 0.1%.
- Growth rate of a small difference (60-wide tissue, one start each): +0.133 +- 0.015 free, +0.001 +- 0.002 with the push everywhere. So the free part is chaotic and the push removes the growth.
- The push is not tiny: rms 0.21 against a beat of rms 0.85 inside the disc.

**By hand.** Place and size of the held disc; the single whirl seeded in it at t = 0 (the rest starts random); the random seed; the instant, chosen from 14; the crop; the levels and colours. The field is softened by a Gaussian of 1.1 units (2 mm on paper) before drawing, which rounds the seams where waves collide. Closed or cut lines shorter than 9 units (17 mm) are left out.

**Balance.** The great whirl, right of centre, against the many small broken ones on the left. The half whirl links them. The quiet places are the open red cells upper left and the wide blue band lower right.

**Gate.** PASS, crowding 0, hotspot 42 mm, 224 strokes, 3 pens, crash_ends 0. Open ends are lines leaving the page with the field.

**Drafts.** `explore*.png` (parameters and other placements: whirl on the left, straight front, several whirls), `contact.png` (instants), `variants.png` (six compositions), `v1.png`, `v2.png` (= final).

**Weakness.** The far left reads as map contours in places: many fragments there are blobs, not readable spirals.
