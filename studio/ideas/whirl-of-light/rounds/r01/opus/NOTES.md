# WHIRL OF LIGHT, r01 / opus

**What one line is.** A row of light states that lay on one straight line, drawn after two trips round the ring of mirrors.

**What moves it.** The Ikeda map, z -> 1 + 0.9 z exp(i(0.4 - 6/(1+|z|^2))): each trip loses a tenth of the light's amplitude, adds fresh laser light and
turns weak light much more than strong light. So far out the rows stay calm, and in the middle they are wound, stretched and folded.
The map can be run backwards, so rows never cross, never end and never touch. Lines stop only at the frame.

**Layers**
- Red: the one row through the still point (0.533 + 0.247i), the state a trip leaves where it was. It is one stroke of 0.8 m, never lifted.
  Any state beside the still point is thrown away from it 2.4 times farther each trip: this is where control would have to hold.
- Black and blue: 46 rows on each side of it, in strands of six. A strand keeps its pen, so the eye can follow a flat ribbon being
  pulled thin and folded into the whirl.

**By hand.** Two trips (three were tried: crowded, 5.1 %), the direction of the rows (60 degrees from the escape direction of the
still point), their spacing (0.14), the slightly wider lane beside the red row (0.06), strands of six, and the window on the plane.
No line is bent, moved, smoothed or trimmed by hand.

**Balance.** The tight ring left of centre is the weight; the open hooks right of it are the quiet space; the wide corner folds at lower
right answer it. The red row enters top right, circles the whirl, turns at its heart and leaves at the bottom.

**Not in the picture.** This is a finite image, not the attractor itself (that is the limit of many trips). A held eye of red
rings at the still point was drawn (drafts/v2_eye.png) and removed: it looked pasted on and bent the true lines.
So control is only implied by the red row.

**Checks** (`check.py`). The two growth exponents, 0.507 and -0.718, add up to ln(0.9^2) = -0.2107, as the light lost per trip demands (equal to
14 digits); the dimension they give, 1.706, agrees with the value usually quoted for this map (about 1.71, from memory, not looked up).
All drawn rows, taken two trips back, are straight to 2e-14.

**Drafts.** sk1, sk2: parallel rows, circles and the bare unstable manifold, one to nine trips. v1_three: three trips. two/: two trips.
v2_eye: with the held eye. v3, v4: larger whirl, frame adjusted so no line grazes the edge.
