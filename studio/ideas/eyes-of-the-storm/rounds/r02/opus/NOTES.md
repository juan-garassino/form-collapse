# Eyes of the storm, r02 / opus

**One line is** the same closed path of the Lorenz flow (heat 28), once round each still point, under one steady sideways push. It is unstable: a real trajectory never stays on it.

| layer | what it is |
|---|---|
| black, 13 strands | that closed path with a constant added to dx/dt: -35 to 30 in even steps of 5, without 0 (`pushed.py`: Newton shooting, continued in the push; saved in `pushed.npz`) |
| red strand | the same path with no push |
| red discs | the two still points without push: balls of the same size in the flow, one bigger because it is nearer. Each ring is centred on the still point under a little more push (0 at the rim, towards 9 at the heart) |

**What changed from r01.** There the strands were different heats: more heat makes both loops grow, so on a figure of eight the ribbon had to turn over twice, and those two places were the bundles at the left of the small eye and at the bottom. A push makes one loop grow while the other shrinks, so the order of the strands never flips. Measured: no neighbouring strands cross anywhere outside the throat, and the two bundles are gone.

**Swell:** the ribbon is about 16 mm across at its narrowest and 93 mm at the right tip; the gaps go from 0.8 mm to 12.6 mm. No spacing was adjusted by hand: the push steps are even, and the flow and the near viewpoint do the rest.

**By hand:** the viewpoint (perspective from close by, turned 49 degrees; from a search for no turning over, clear gaps and unequal loops, then chosen by eye), the range and step of the push, the ball size (3.4, was 4), the ring spacing.

**Balance:** the small dense loop at upper left holds the wide open sweep to the right; the big disc sits low beside the throat. Upper right and lower left stay empty. Red runs through the whole ribbon as well as the eyes.

**Known weak points:** the ribbon still crosses itself once, at the throat, as any path round both eyes in this view must. There it is a woven patch and the darkest place in the black; crossings are about 33 degrees in the middle case and 12 at the shallowest. The outermost gaps at the right are wide (12 mm). 14 strands instead of 6.

**Gate:** PASS, crash_ends 0, crowding 1.2 % (r01: 2.8 %). Renders in about a second. Earlier renders d1 to d4 and the searches are in `drafts/` (`tune.py` and `zero.py` belong to earlier versions of `piece.py`).
