# Eyes of the storm, r03 / opus

**One line is** the same closed path of the Lorenz flow (heat 28), once round each still point, under one steady sideways push. It is unstable: a real trajectory never stays on it.

| layer | what it is |
|---|---|
| black, 6 strands | that closed path with a constant added to dx/dt: -30, -20, -10, 10, 20, 30 (`pushed.py`: Newton shooting, continued in the push; saved in `pushed.npz`, both copied unchanged from r02) |
| red strand | the same path with no push, the middle of the seven |
| red discs | the two still points without push: balls of the same size in the flow, one bigger because it is nearer. Each ring is centred on the still point under a little more push (0 at the rim, towards 9 at the heart) |

**Changed from r02, in the critic's order (all three accepted)**
1. Throat: 7 strands instead of 14. There are 49 crossings, one for each pairing of 7 strands with 7, where r02 had 14 with 14 (196). The woven patch is now an open lattice.
2. Right side of the small loop: the halving cured it, so no strand was dropped and nothing was respaced. Neighbours there are at least about 2.2 mm apart just before the throat.
3. Disc rims: 9 rings instead of 11 in the small disc, 11 instead of 14 in the big one. The gap is 0.9 mm at the rim (measured on the tight side) and widens to 1.4 to 1.8 mm at the heart.

**By hand:** the viewpoint (from close by, turned 49 degrees; kept from r02), the range and step of the push, the ball size (3.4), the ring spacing. The distances between strands are not adjusted: the push steps are even, and the flow and the viewpoint do the rest.

**Balance:** the small, closer-set loop at upper left holds the wide open sweep to the right; the big disc sits low beside the throat. Upper right and lower left stay empty. Red runs through the whole ribbon as well as the eyes.

**Known weak points:** the ribbon still crosses itself at the throat, as r02 found any path round both eyes must in this view. These are real crossings, not tangential merges: about 47 degrees in the middle case, 12 at the shallowest. With fewer strands the gaps at the right tip are wide, up to about 23 mm, so the outermost strand there stands rather alone.

**Gate:** PASS, crash_ends 0, open ends 0, crowding 0.5 % (r02: 1.2 %), ink 5.6 m (r02: 10.3 m). One render was enough: `drafts/d1.png`, crops in `drafts/d1_crops.png`, measurements from `drafts/check.py`.
