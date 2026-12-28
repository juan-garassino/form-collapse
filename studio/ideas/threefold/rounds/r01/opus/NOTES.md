# THREEFOLD r01 / opus

**One line:** all the starting points that the Thomas flow carries to the same height on its symmetry axis.

Each point of the page is a start on a plane square to the (1,1,1) axis (2.0 from the origin). The flow x' = sin y - a x, y' = sin z - a y,
z' = sin x - a z, with a = 0.09, carries it for 4.5 time units, and we keep how far along the axis it ends. The sheet is 26 even height steps of that
one smooth function. Swapping x to y to z leaves the equations unchanged, so the drawing repeats every 120 degrees round the axis.
Tight lines: neighbours that are being torn apart. Open paper: neighbours that stay together.

**Layers**
- black: starts that end high (above 2.35). They form the three-bladed rotor and its still middle.
- blue: starts that end between 0.86 and 2.35, the border of every blade.
- red: starts that end low (below 0.86), the counter-blades that hook into the black ones.

**By hand:** damping, plane, time, page crop and 20 degree turn; axis placed right of the page centre and slightly low; number of steps; the two heights
where the colour changes; closed specks under 6 mm left out. Lines are smoothed by about 0.5 mm to remove the grid. Nothing is bent, merged or trimmed.

**Balance:** the empty triangle on the axis is the quiet space, held by three dense blades. The off-centre rotor is answered by the folds at upper left and
upper right and the open paper at the top left. The field runs off all four sides.

**Checks** (`simulate.py` prints them)
- Independent: volume left by the flow, from finite differences, 0.29671002 at 20 starts; Liouville's exact exp(-3 a t) = 0.29671001.
- Against another integrator (DOP853): largest difference 5e-9.
- Turning 200 starts by 120 and 240 degrees changes the height by at most 1e-14; by 90 degrees, up to 5.3. The symmetry is in the equations, so this
  checks the code and the page geometry, not a discovery.
- Chaos: largest exponent 0.093 (median; 0.079 to 0.106 for the middle 80 % of 200 starts). The first version used a = 0.12, which gave about 0:
  not chaotic. A scan (`drafts/scan.py`) found every start chaotic at 0.09, so the damping was moved.

**Gate:** PASS, 3 pens, 130 strokes, 24.8 m of ink, crowded 0.3 %, hotspot 42 mm, crash_ends 0. Open ends are all on the page edge.

**Sketched and left:** ribbons of threefold periodic orbits, followed as the damping changes (`drafts/families.png`): the Halvorsen trefoil piles ink at its
folds and looks like a familiar knot; the Thomas propeller bunches at its tips. So this sheet is not the woven over-and-under knot of the brief.

**Weak points:** 4.5 time units is only the start of the chaos: the sheet shows the first folds, not the long-run attractor. The crop hides part of the
symmetry, so the outer page reads as a flowing field first. It shares the level-line language of fate-map.

`drafts/render_v1..v4.png` are the four versions; `orbits.py` holds the flow and the orbit solver used for the sketches.
