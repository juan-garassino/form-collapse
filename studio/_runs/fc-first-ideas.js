export const meta = {
  name: 'controlled-chaos-first-ideas',
  description: 'Controlled chaos: eight different first ideas for pen-plotter prints, one Opus designer each',
  phases: [{ title: 'Design' }],
}
const REPO = '~/Desktop/form-collapse'
const IDEAS = ["endless-loops", "the-parting", "stretch-and-fold", "fate-map", "the-branching", "islands", "two-hands", "eyes-of-the-storm"]
const D = { type: 'object', properties: { ok: { type: 'boolean' }, one_line_is: { type: 'string' }, concept: { type: 'string' }, gate_verdict: { type: 'string' }, crash_ends: { type: 'number' }, honest_weakness: { type: 'string' }, next_step: { type: 'string' } }, required: ['ok', 'one_line_is', 'concept', 'gate_verdict', 'crash_ends', 'honest_weakness', 'next_step'] }
const prompt = s => { const dir = `studio/ideas/${s}/rounds/r01/opus`; return `You are a DESIGNER of pen-plotter prints about controlled chaos, and your own severe critic. Working directory: ${REPO}.
Read studio/STUDIO.md (the owner's rules outrank everything), your brief studio/ideas/${s}.md, and the docstrings of studio/kit/chaos.py, field.py, forms.py and page.py. Look at the image ~/Desktop/event-horizon/studio/plates/lensed-sky/rounds/r12/opus-a/render.png (the owner called it amazing: this is the line quality to reach), and at ~/Desktop/event-horizon/studio/plates/arcs-orbits/rounds/r14/opus/render.png (chosen as final: how little can be enough).
This is a FIRST IDEA round: the owner will look at eight different ideas and choose which deserve more work. So the idea must be bold and clear at arm's length, and the drawing already clean. Think of two or three compositions, sketch them quickly at low cost, choose the strongest, then draw it well.
DELIVERABLE, only inside ${dir}/ (create it): piece.py with \`def piece()\` returning {"layers": [(label, colour, strokes), ...], "bounds": (x0, y0, x1, y1)}, strokes = N x 2 numpy arrays in world units with y up, bounds with aspect 267 : 180, using \`from page import *\`, \`from field import *\`, \`from forms import *\`, \`import chaos\`. Render: \`OMP_NUM_THREADS=1 .venv/bin/python scripts/studio_render.py ${dir}/piece.py\`. stats.json must say PASS (crowded_share 3%, hotspot 55 mm, 1500 strokes, 3 pens); crash_ends as near 0 as the idea allows (true crossings of a path with itself are fine; dead stops are not). The piece must render in under a minute: save slow computations as small .npz files beside it.
Look at render.png AND at zoomed crops, then revise, at most 4 times, earlier renders kept in ${dir}/drafts/. Then NOTES.md: what one line is; which function or trajectory each layer is; what is by hand; what balances what.
Do not launch subagents or skills. No git commands that change state. Do not open windows on the screen. Edit nothing outside ${dir}/. Never touch other ideas. The machine is shared: one process at a time, OMP_NUM_THREADS=1.
Return the structured result; ok=false with the reason if no render passes.` }
const out = await parallel(IDEAS.map(s => () => agent(prompt(s), { label: s, phase: 'Design', model: 'opus', schema: D }).then(r => ({ slug: s, ...r }))))
return out.filter(Boolean)
