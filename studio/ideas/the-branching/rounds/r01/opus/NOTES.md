# THE BRANCHING, r01 / opus

**The idea.** The river is the white of the paper. It enters wide at the left, divides in two, in four, in eight, and breaks into closed
eddies. The red line goes straight through.

**One line** joins all states that miss themselves by the same amount after a few steps. Black misses upward, blue misses downward.
Where the miss is nothing the state repeats, no line is drawn, and that is the river.

**System.** The logistic map x -> 1 - a x^2. Left to right: a from 0.5 to 1.78 (first division at 0.75, then 1.25, 1.368; chaos from 1.401).
Bottom to top: the state, measured from the held one. (`kit/chaos.py` holds flows, not maps, so the map is written out in `piece.py`.)

**Layers**
- black, blue: level lines of f^n(x) - x, positive and negative. n is 2, then 4, then 8 as the river divides; eight steps are used first
  near the river and only later everywhere. Where the miss changes very fast it is divided by its slope.
- red: the state x* = f(x*), unstable after the first division, the one control keeps alive. Straight because everything is measured from it.

**By hand**
- where along the sheet each division sits (17, 40, 57 % of the width) and the vertical opening around the red line;
- the clear channel beside the red line (the field is damped within about 4.5 mm);
- the blend from 2 to 4 to 8 steps, the two-step field on the banks, the level spacing, a 1.6 mm softening; scraps are left out.
So the lines are level lines of a composed field, not of one bare formula.

**Balance.** Open parallel lines at the left against small closed eddies at the right; the big blue body below the red line against the smaller black
one above; the red line sits about two thirds up; the quiet space is the white fork at the left.

**Weak points**
- The lowest branch of the river closes up at the lower right, where the calm bank was given priority. `drafts/v4.png` keeps it open but
  has loose hooks on the top and bottom edges.
- The third division is small, and the chaos is eddies rather than the woven texture the brief describes.
- The little blue eye under the red line comes from the 4-to-8 blend, not from the map alone.

Drafts: `sketch1-3.png` (three compositions: forced river, images of the critical point, level lines), `v1` to `v5`; v5 is the delivered render.
