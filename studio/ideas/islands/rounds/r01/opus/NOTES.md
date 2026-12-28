# Islands, r01 / opus

**One line** is one starting state of the kicked rotor, followed for 24 000 kicks: it stays on that closed curve for ever.

The standard map (p' = p - K sin x, x' = x + p') at K = 0.96, just before its last smooth curve breaks (0.9716), drawn round:
angle on the sheet is the rotor's angle, radius is its speed. The map repeats with speed, so the islands repeat outwards.

- **Black, coasts**: invariant loops in the outer part of each island. The two great islands are the rotor at rest and the rotor making one
  full turn per kick; the crescents are the smaller chains (half turn, third of a turn and so on).
- **Blue, hearts**: loops holding less than 30 % of the area of their island's outermost drawn loop, and the two small islands inside the great one.
- **Red, last rings**: curves that still go all the way round. Chaos on one side of a red ring can never reach the other side.
- **White**: mostly the chaotic sea. It also holds the slivers too thin for the pen, and orbits left out for spacing.

**Computed** (`curves.py`, about a minute, saved in `curves_0.96.npz`): seeds on the map's four symmetry lines; a seed stays only if its orbit is
regular (weighted Birkhoff average) and its points, sorted by angle, form one smooth loop. Frayed outer coasts are rejected.

**By hand**: K; the page centre, scale and empty middle; the instant between two kicks (0.3 of the way), which winds the crescents and swings the
second great island to the right; the spacing (1.25 mm, opening towards the hearts, 2 mm of sea between islands); the blue threshold;
one lone line left out of the top right corner; small chains that would crowd the empty middle left out.

**Balance**: the bean, upper left, against the tall island, right; the empty middle under the bean is the quiet space; the red rings tie the two.

**Weakness**: crescent tips are very sharp, and the page samples lines every 0.5 mm, so some look slightly blunt up close.
The page edge cuts the right-hand island and the corner islands.
