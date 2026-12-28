export const meta = {
  name: 'controlled-chaos-second-round',
  description: 'Controlled chaos: four chosen ideas, redesigned, criticised together, then finished',
  phases: [{ title: 'Design' }, { title: 'Critique' }, { title: 'Finish' }],
}
const REPO = '~/Desktop/form-collapse'
const FIX = {
  'the-parting': 'Keep: the empty left third, the single red wave, the braided delta with lens-shaped white cells. Fix: the red held line gets lost in the right half, so give it presence with its own clear white channel that the free lines part around; thin the near-parallel ribbons just below it; make the delta less symmetrical (a different start spacing). The right end must feel like the lines leave with the whole field, not like a cut. State honestly in NOTES.md how the true parting was spread along the page.',
  'fate-map': 'Keep: one continuous landscape, the large quiet island ringed in red, the tight folds. Fix: the two eyes side by side still hint at the usual butterfly, so make the island larger and dominant and push the folded eye partly off the page; calm the loose lower right corner; widen narrow fold tips; let the outer edge be where the lines themselves turn or thin out, not a rectangle that stops them, if the field allows it.',
  'eyes-of-the-storm': 'Keep: few closed strokes, strong asymmetry, two red discs, generous white. Fix: the big loops at the right feel empty and thin beside the discs, so give the ribbon weight and a clear swell and narrowing with spacing that scales smoothly; clear the shallow-angle bundle at the left of the small eye and at the bottom. Do not add furniture: if adding does not help, remove.',
  'two-hands': 'Keep: the wide free wing, the small dense red eye that the free lines never enter, the red running on both outline and eye, and the real trained agent (rossler_hold). Fix: the messy fold at top centre where the sheet crosses itself (choose another view, use hidden lines with a clean contour, or fewer lines); the small steps where lines merge, so merges become truly tangent; more air overall, since crowding is close to the limit; make the moment the agent takes over the clear drama of the sheet.',
}
const S = Object.keys(FIX)
const D = { type: 'object', properties: { ok: { type: 'boolean' }, one_line_is: { type: 'string' }, what_changed: { type: 'string' }, gate_verdict: { type: 'string' }, crash_ends: { type: 'number' }, honest_weakness: { type: 'string' } }, required: ['ok', 'one_line_is', 'what_changed', 'gate_verdict', 'crash_ends', 'honest_weakness'] }
const C = { type: 'object', properties: { pieces: { type: 'array', items: { type: 'object', properties: { slug: { type: 'string', enum: S }, better_than_r01: { type: 'boolean' }, grade: { type: 'string' }, keep: { type: 'string' }, fixes: { type: 'array', items: { type: 'string' } } }, required: ['slug', 'better_than_r01', 'grade', 'keep', 'fixes'] } } }, required: ['pieces'] }
const rules = `Working directory: ${REPO}. Read studio/STUDIO.md first (the owner's rules outrank everything). Do not launch subagents or skills. No git commands that change state. Do not open windows on the screen. The machine is shared: one process at a time, OMP_NUM_THREADS=1.`
const deliver = dir => `DELIVERABLE, only inside ${dir}/ (create it; every scratch file also goes in ${dir}/drafts/, never in a shared temporary folder): piece.py with piece() returning {"layers": [(label, colour, strokes), ...], "bounds": (x0, y0, x1, y1)}, aspect 267 : 180, y up. Render: OMP_NUM_THREADS=1 .venv/bin/python scripts/studio_render.py ${dir}/piece.py. stats.json must say PASS; crash_ends 0 or each one explained. It must render in under a minute (save slow computations as small .npz beside it). Look at render.png AND zoomed crops and revise at most 4 times, earlier renders kept in ${dir}/drafts/. Then NOTES.md: what one line is, which trajectory or function each layer is, what is by hand, what balances what. Edit nothing outside ${dir}/. Return the structured result; ok=false with the reason if no render passes.`
const design = s => `You are a DESIGNER of pen-plotter prints about controlled chaos. ${rules}
Read studio/ideas/${s}.md, everything in studio/ideas/${s}/rounds/r01/opus/ (look at render.png, read piece.py and NOTES.md) and the docstrings in studio/kit/. For the line quality to reach, look at ~/Desktop/event-horizon/studio/plates/lensed-sky/rounds/r12/opus-a/render.png.
The idea was chosen to go further. Make the second round: ${FIX[s]}
${deliver(`studio/ideas/${s}/rounds/r02/opus`)}`
const crit = `You are the CRITIC of a pen-plotter studio, severe and concrete. ${rules}
For each of these ideas: ${S.join(', ')}: look at studio/ideas/<slug>/rounds/r01/opus/render.png and studio/ideas/<slug>/rounds/r02/opus/render.png, whole and in zoomed crops, and read r02's stats.json and NOTES.md. Judge as the owner would: is it a beautiful poster at arm's length, balanced, one continuous field, lines that merge tangentially, nothing trimmed or crashing, spacing that scales, every line real, no knot of ink? Check that NOTES.md claims match piece.py. Give a letter grade, say honestly whether r02 is better than r01, what must be kept, and at most four fixes in order of importance, each with its place on the sheet in mm from the top left. Prefer removing to adding. Write only temporary crops, in studio/ideas/<slug>/rounds/r02/opus/drafts/. Change nothing else.`
const finish = (s, c) => `You are the FINISHER of a pen-plotter print about controlled chaos. ${rules}
Read studio/ideas/${s}.md and look at both renders and both piece.py in studio/ideas/${s}/rounds/r01/opus/ and studio/ideas/${s}/rounds/r02/opus/ (r02 may be missing or failed; then start from r01). The critic says: ${JSON.stringify(c || 'no critique available: judge it yourself against studio/STUDIO.md')}
Start from the better round, keep what the critic says to keep, make the fixes in that order, and refuse a fix that makes the sheet worse (say so in NOTES.md).
${deliver(`studio/ideas/${s}/rounds/r03/opus`)}`

const drafts = await parallel(S.map(s => () => agent(design(s), { label: `design:${s}`, phase: 'Design', model: 'opus', schema: D })))
const review = await agent(crit, { label: 'critic', phase: 'Critique', model: 'opus', schema: C })
const by = s => review && review.pieces.find(p => p.slug === s)
const done = await parallel(S.map(s => () => agent(finish(s, by(s)), { label: `finish:${s}`, phase: 'Finish', model: 'opus', schema: D })))
return S.map((s, i) => ({ slug: s, design: drafts[i], critique: by(s) || null, finish: done[i] }))
