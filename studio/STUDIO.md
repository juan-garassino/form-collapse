# The controlled-chaos studio

Pen-plotter prints (A4 landscape, 0.3 mm pen) about one thing: a system nobody can predict, and the smallest touch that holds it.
Same loop as the black-hole studio in `event-horizon`: idea, designer, critic, finisher, owner. Rounds are never overwritten.

- `studio/ideas/<slug>.md` is the brief; candidates live in `studio/ideas/<slug>/rounds/rNN/<line>/` (`piece.py`, `render.svg`, `render.png`,
  `plate.gcode`, `stats.json`, `NOTES.md`, and the owner's `vote.txt`, `feedback.md`, `marks.json`).
- Kit in `studio/kit/`: `chaos.py` (flows, fixed points, unstable periodic orbits, control), `field.py` (one continuous field), `forms.py` (camera,
  hidden lines, fills), `page.py` (finishing), `gate.py` (paper safety).
- `.venv/bin/python scripts/studio_render.py <piece.py>`; `.venv/bin/python scripts/studio_gallery.py --no-open` (http://127.0.0.1:8767, `/review`, `/rank`, `/final`).

## What the owner wants (gathered from the black-hole and prompt-plot studios; outranks critics)
- **Poster first.** Beautiful and surprising before it is read, then true. Composed by hand: few big placed elements, balance, proportion, one gesture,
  one quiet space. Not a scientific plot, not a default 3D view of an attractor in the middle of the page.
- **Every line is something real**: say in one short sentence what a single line is. Nothing decorative.
- **One continuous field.** Lines flow, part and merge tangentially. They never crash into another line at an angle, are never trimmed or sawn off
  at an edge, and never look like offsets of each other. Spacing scales smoothly.
- **Less is better when adding does not help.** "As adding makes it worse, maybe we need to remove." More lines only with a thought behind them.
- **Fitted, elegant lines.** No thick multi-pass bars, no piled-up ink, no zigzag hatch, no claws, no lone hairlines without meaning.
- **Do not break the paper**: lines at least 0.45 mm apart where they run together; where paths converge, let some merge or leave a clear hole.
- **Balanced, not saturated**: no knot of lines in one place with an empty page around it. "The spacing might be too tight, just a bit more."
- **Colour is mixed through the sheet**, not one side black and the other red. At most 3 pens, each with a meaning.
- **Smooth, not polygonal.** Curves sampled finely.
- **No text.**
- Movements may lend vocabulary; never copy or re-stage a specific existing artwork.

## After round 3 (owner, 2026-12-26)
- Agreed bases: the-parting r02, eyes-of-the-storm r02, fate-map r01, two-hands r01 body with r03 clean lines.
- Do not empty a sheet to make it clean: fate-map r02/r03 and two-hands r03 lost their richness. Remove what is wrong, keep the body.
- A field that covers the whole page may run off it on all sides (as Lensed Sky does); do not shrink it into closed pebbles.
- "We have other types of chaoses we are not using": the set must cover different kinds of chaos (fluids, gravity, waves, light, billiards, maps),
  not many views of Lorenz and Rossler.
