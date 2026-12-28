"""Review page for studio candidates: every render under studio/*/*/rounds/ on one
page, each with a feedback box that saves to ``feedback.md`` beside the render.

    python scripts/studio_gallery.py            # serve on http://127.0.0.1:8767 and open it
    python scripts/studio_gallery.py --port N   # another port (default 8767)

/review goes through the renders one at a time; /rank has one row per piece, dragged into order of preference
(best on the left), saved to ``ranking.json`` in the piece's folder (row order: ``studio/ranking.json``).
/final is where the owner ticks the versions that make the final catalogue, saved to ``studio/final.json``.

The page is rebuilt on every load, so a refresh shows new renders. Local only.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[1] / "studio").resolve()
THUMBS = Path(tempfile.gettempdir()) / "fc-studio-thumbs"
PIECE = re.compile(r"^[\w-]+/[\w-]+$")
FINAL_LOCK = threading.Lock()
CAND = re.compile(r"^[\w-]+/[\w-]+/rounds/r\d\d/[\w-]+$")

CSS = """
body{font:14px/1.45 -apple-system,sans-serif;background:#1b1b1b;color:#ddd;margin:24px}
h1{font-size:18px} h2{font-size:15px;margin:32px 0 8px;letter-spacing:.08em;text-transform:uppercase}
.row{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px}
figure{margin:0;background:#262626;padding:8px;border-radius:6px}
img{width:100%;display:block;border-radius:3px}
figcaption{padding:6px 0;font-size:12px} b{color:#fff}
textarea{width:100%;box-sizing:border-box;min-height:64px;background:#171717;color:#eee;
border:1px solid #444;border-radius:4px;padding:6px;font:13px/1.4 -apple-system,sans-serif;resize:vertical}
textarea:focus{outline:none;border-color:#c33}
.st{font-size:11px;color:#888;height:14px} .st.ok{color:#7c7} .st.err{color:#e66}
.top{color:#999;font-size:12px}
h3{font-size:13px;margin:22px 0 6px;color:#fff;font-weight:600} h3 span{color:#999;font-weight:400}
nav{position:sticky;top:0;background:#1b1b1bf2;padding:8px 0;z-index:2;border-bottom:1px solid #333}
nav a{display:inline-block;margin:2px 10px 2px 0;font-size:12px;color:#ccc;text-decoration:none}
nav a:hover{color:#fff} nav small{color:#777}
.vote{display:flex;gap:6px;margin:0 0 6px}
.vote button{flex:1;padding:6px 0;font-size:16px;background:#171717;color:#bbb;border:1px solid #444;border-radius:4px;cursor:pointer}
.vote button:hover{border-color:#888}
.vote button.on[data-v=up]{background:#1f4d2b;border-color:#5c5;color:#fff}
.vote button.on[data-v=down]{background:#5a1f1f;border-color:#e66;color:#fff}
figure.up{outline:2px solid #3a7} figure.down{outline:2px solid #a44}
"""

JS = """
document.querySelectorAll('textarea').forEach(t=>{
  const st=t.nextElementSibling; let timer=null, last=t.value;
  const save=()=>{ if(t.value===last) return;
    const v=t.value; st.className='st'; st.textContent='saving…';
    fetch('/feedback',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({dir:t.dataset.dir,text:v})})
    .then(r=>{ if(!r.ok) throw 0; last=v; st.className='st ok'; st.textContent='saved'; })
    .catch(()=>{ st.className='st err'; st.textContent='not saved — is the server still running?'; }); };
  t.addEventListener('input',()=>{ clearTimeout(timer); st.className='st'; st.textContent='…'; timer=setTimeout(save,800); });
  t.addEventListener('blur',()=>{ clearTimeout(timer); save(); });
});
document.querySelectorAll('.vote').forEach(box=>{
  const fig=box.closest('figure'), ta=fig.querySelector('textarea'), st=fig.querySelector('.st');
  const paint=v=>{ box.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.v===v));
    fig.classList.toggle('up',v==='up'); fig.classList.toggle('down',v==='down');
    ta.placeholder = v==='down' ? 'Thumbs down = full review. What is wrong? (optional)' : v==='up' ? 'Thumbs up. Anything to keep or push? (optional)' : 'Your feedback on this one'; };
  paint(box.dataset.vote);
  box.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{
    const v = box.dataset.vote===b.dataset.v ? '' : b.dataset.v;
    fetch('/vote',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dir:box.dataset.dir,vote:v})})
    .then(r=>{ if(!r.ok) throw 0; box.dataset.vote=v; paint(v); st.className='st ok'; st.textContent='saved'; if(v==='down') ta.focus(); })
    .catch(()=>{ st.className='st err'; st.textContent='not saved — is the server still running?'; }); }));
});
"""


def _verdict(d: Path) -> str:
    c = d / "critique.md"
    if not c.exists():
        return "baseline" if d.name == "baseline" else "no critique yet"
    t = c.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"verdict\W*\s*(pass|fail)", t, flags=re.I)
    a = re.search(r"average\D{0,12}(\d+(?:\.\d+)?)", t, flags=re.I)
    return " · ".join(x for x in [m.group(1).upper() if m else "", f"avg {a.group(1)}" if a else ""] if x) or "critiqued"


def _heading(domain: str, slug: str) -> str:
    md = ROOT / domain / f"{slug}.md"
    if md.exists():
        first = md.read_text(encoding="utf-8", errors="ignore").split("\n", 1)[0].lstrip("# ").strip()
        if first:
            return first
    return slug


def build_page() -> str:
    topics: dict[str, dict[str, list[Path]]] = {}
    for png in sorted(ROOT.glob("*/*/rounds/r[0-9][0-9]/*/render.png")):
        topics.setdefault(png.parents[4].name, {}).setdefault(png.parents[3].name, []).append(png)
    n = sum(len(v) for t in topics.values() for v in t.values())
    out = [
        f"<!doctype html><meta charset=utf-8><title>Studio review</title><style>{CSS}</style>",
        f"<h1>Studio review — {n} renders, {sum(len(t) for t in topics.values())} pieces, {len(topics)} topics</h1>",
        "<p class=top><a href='/review' style='color:#fff'>Quick review, one at a time &rarr;</a> &nbsp; <a href='/rank' style='color:#fff'>Order by preference, one row per piece &rarr;</a> &nbsp; Or thumbs up or down under any plot (saved to vote.txt; down means full review), and type notes if you want (saved to feedback.md). Refresh for new renders.</p>",
        "<nav>" + "".join(
            f"<a href='#{html.escape(d)}'>{html.escape(d)} <small>{sum(len(v) for v in t.values())}</small></a>" for d, t in topics.items()
        ) + "</nav>",
    ]
    for domain, pieces in topics.items():
        out.append(f"<h2 id='{html.escape(domain)}'>{html.escape(domain)}</h2>")
        for slug, pngs in pieces.items():
            out.append(f"<h3>{html.escape(_heading(domain, slug))} <span>· {html.escape(slug)}</span></h3><div class=row>")
            for png in pngs:
                d = png.parent
                rel = d.relative_to(ROOT).as_posix()
                fb = d / "feedback.md"
                text = fb.read_text(encoding="utf-8") if fb.exists() else ""
                vf = d / "vote.txt"
                vote = vf.read_text(encoding="utf-8").strip() if vf.exists() else ""
                out.append(
                    f"<figure><a href='/{rel}/render.png' target=_blank><img loading=lazy src='/{rel}/render.png?m={int(png.stat().st_mtime)}'></a>"
                    f"<figcaption><b>{html.escape(d.parent.name)} · {html.escape(d.name)}</b> — {html.escape(_verdict(d))}</figcaption>"
                    f"<div class=vote data-dir='{html.escape(rel)}' data-vote='{html.escape(vote)}'>"
                    f"<button data-v=up title='Good: keep and build on it'>&#128077;</button>"
                    f"<button data-v=down title='Bad: needs a full review'>&#128078;</button></div>"
                    f"<textarea data-dir='{html.escape(rel)}' placeholder='Your feedback on this one'>{html.escape(text)}</textarea>"
                    f"<div class=st></div></figure>"
                )
            out.append("</div>")
    out.append(f"<script>{JS}</script>")
    return "\n".join(out)


REVIEW = """<!doctype html><meta charset=utf-8><title>Studio review</title><style>
html,body{height:100%;margin:0;background:#141414;color:#ddd;font:14px/1.4 -apple-system,sans-serif;overflow:hidden}
#wrap{height:100%;display:flex;flex-direction:column;align-items:center;padding:10px;box-sizing:border-box;gap:8px}
#bar{width:100%;display:flex;justify-content:space-between;color:#999;font-size:12px} #bar a{color:#ccc}
#card{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;width:100%;transition:transform .18s,opacity .18s}
#card img{max-width:100%;max-height:100%;background:#fff;border-radius:4px;box-shadow:0 4px 30px #000}
#card.up{transform:translateX(40%) rotate(6deg);opacity:0} #card.down{transform:translateX(-40%) rotate(-6deg);opacity:0}
#card{position:relative} #img{user-select:none;-webkit-user-drag:none}
#ov{position:absolute;cursor:crosshair}
.mk{position:absolute;border:2px solid #e33;background:#e3333322;box-sizing:border-box}
.mk span{position:absolute;left:-2px;top:-20px;background:#e33;color:#fff;font-size:11px;padding:1px 5px;white-space:nowrap;border-radius:3px 3px 0 0;max-width:340px;overflow:hidden;text-overflow:ellipsis}
.mk i{position:absolute;right:-9px;top:-9px;width:16px;height:16px;line-height:15px;text-align:center;background:#222;color:#fff;border:1px solid #e33;border-radius:50%;font-style:normal;font-size:11px;cursor:pointer}
.mk.tmp{border-style:dashed}
#cap a{color:#9bf}
#cap b{color:#fff} #cap .v{margin-left:8px}
#ctl{display:flex;gap:10px;align-items:stretch;width:min(900px,100%)}
#ctl button{width:90px;font-size:26px;border-radius:8px;border:1px solid #444;background:#1c1c1c;color:#ddd;cursor:pointer}
#ctl button.nav{width:56px;font-size:18px;color:#999} #ctl button.nav:hover{border-color:#999;color:#fff}
#dn:hover,#dn.on{background:#5a1f1f;border-color:#e66} #up:hover,#up.on{background:#1f4d2b;border-color:#5c5}
#note{flex:1;min-height:52px;background:#1c1c1c;color:#eee;border:1px solid #444;border-radius:8px;padding:8px;font:13px/1.4 -apple-system,sans-serif;resize:none}
#note:focus{outline:none;border-color:#c33} #hint{color:#777;font-size:11px}
</style><div id=wrap>
<div id=bar><span id=pos></span><span><label><input type=checkbox id=all> include already voted</label> &nbsp; <a href="/rank">order by preference</a> &nbsp; <a href="/">grid view</a></span></div>
<div id=card><img id=img draggable=false><div id=ov></div></div>
<div id=cap></div>
<div id=ctl><button id=prev class=nav title="Previous, no vote (up arrow)">&#9664;</button><button id=dn title="Bad: full review (left arrow)">&#128078;</button><textarea id=note placeholder="Optional note"></textarea><button id=up title="Good (right arrow)">&#128077;</button><button id=nxt class=nav title="Next, no vote (down arrow or space)">&#9654;</button></div>
<div id=hint>&rarr;&rarr; thumbs up, no message &nbsp;·&nbsp; &larr;&larr; thumbs down, no message &nbsp;·&nbsp; one press: vote, type a note, Enter &nbsp;·&nbsp; drag on the picture to box what makes no sense &nbsp;·&nbsp; &#9664; &#9654; (or &uarr; &darr;, space) move without voting</div>
</div><script>
const ALL=__DATA__; let list=[], i=0;
const $=id=>document.getElementById(id), post=(u,b)=>fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
function build(){ list=$('all').checked?ALL.slice():ALL.filter(c=>!c.vote); i=0; show(); }
function show(){ const c=list[i], card=$('card'); card.className=''; armed='';
  if(!c){ $('img').style.display='none'; $('ov').innerHTML=''; $('cap').innerHTML='<b>Nothing left to review.</b> Tick "include already voted" to go through everything.'; $('pos').textContent=''; $('note').value=''; return; }
  $('img').style.display=''; $('img').src='/'+c.dir+'/render.png?m='+c.m; drawMarks();
  $('cap').innerHTML='<b>'+c.title+'</b> · '+c.round+' · '+c.line+' — '+c.verdict+' &nbsp;<a target=_blank href="/'+c.dir+'/render.png">full size</a>'+(c.vote?'<span class=v>'+(c.vote==='up'?'&#128077;':'&#128078;')+'</span>':'');
  $('pos').textContent=(i+1)+' / '+list.length; $('note').value=c.text||''; $('note').blur();
  $('up').classList.toggle('on',c.vote==='up'); $('dn').classList.toggle('on',c.vote==='down'); }
function saveNote(){ const c=list[i]; if(!c) return Promise.resolve(); const t=$('note').value; if(t===(c.text||'')) return Promise.resolve(); c.text=t; return post('/feedback',{dir:c.dir,text:t}); }
function next(cls){ saveNote().then(()=>{ $('card').className=cls||''; setTimeout(()=>{ i=Math.min(i+1,list.length); show(); },cls?170:0); }); }
let armed='', armedText='';
function vote(v){ const c=list[i]; if(!c) return;
  if(armed===v){ armed=''; next(v); return; }
  c.vote=v; armed=v; post('/vote',{dir:c.dir,vote:v}).then(()=>{ $('dn').classList.toggle('on',v==='down'); $('up').classList.toggle('on',v==='up');
    $('note').placeholder=(v==='down'?'Thumbs down = full review. What is wrong?':'Thumbs up. What should stay or go further?')+' Enter to continue, or press the arrow again to skip.';
    armedText=$('note').value; $('note').focus(); }); }
function place(){ const r=$('img').getBoundingClientRect(), k=$('card').getBoundingClientRect(), o=$('ov').style;
  o.left=(r.left-k.left)+'px'; o.top=(r.top-k.top)+'px'; o.width=r.width+'px'; o.height=r.height+'px'; }
function drawMarks(){ const c=list[i], ov=$('ov'); ov.innerHTML=''; if(!c) return; place();
  (c.marks||[]).forEach((m,n)=>{ const d=document.createElement('div'); d.className='mk';
    d.style.cssText='left:'+m.x*100+'%;top:'+m.y*100+'%;width:'+m.w*100+'%;height:'+m.h*100+'%';
    const s=document.createElement('span'); s.textContent=(n+1)+(m.note?' '+m.note:''); d.appendChild(s);
    const x=document.createElement('i'); x.textContent='×'; x.title='Remove this box';
    x.onmousedown=e=>{ e.stopPropagation(); e.preventDefault(); c.marks.splice(n,1); saveMarks(c); drawMarks(); }; d.appendChild(x);
    ov.appendChild(d); }); }
function saveMarks(c){ post('/marks',{dir:c.dir,marks:c.marks||[]}); }
$('img').onload=drawMarks; window.addEventListener('resize',drawMarks);
(function(){ const ov=$('ov'); let a=null,t=null;
  const pos=e=>{ const r=ov.getBoundingClientRect(); return [Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),Math.min(1,Math.max(0,(e.clientY-r.top)/r.height))]; };
  ov.addEventListener('mousedown',e=>{ if(e.button!==0||!list[i]) return; e.preventDefault(); a=pos(e); t=document.createElement('div'); t.className='mk tmp'; ov.appendChild(t); });
  window.addEventListener('mousemove',e=>{ if(!a) return; const b=pos(e); t.style.cssText='left:'+Math.min(a[0],b[0])*100+'%;top:'+Math.min(a[1],b[1])*100+'%;width:'+Math.abs(b[0]-a[0])*100+'%;height:'+Math.abs(b[1]-a[1])*100+'%'; });
  window.addEventListener('mouseup',e=>{ if(!a) return; const b=pos(e), c=list[i]; const m={x:Math.min(a[0],b[0]),y:Math.min(a[1],b[1]),w:Math.abs(b[0]-a[0]),h:Math.abs(b[1]-a[1])}; a=null;
    if(c&&m.w>0.012&&m.h>0.012){ const note=window.prompt('What makes no sense here? (optional, Enter to skip)',''); if(note!==null){ m.note=note.trim(); (c.marks=c.marks||[]).push(m); saveMarks(c); } }
    drawMarks(); });
})();
function back(){ saveNote().then(()=>{ i=Math.max(i-1,0); show(); }); }
$('nxt').onclick=()=>next(''); $('prev').onclick=back;
$('up').onclick=()=>vote('up'); $('dn').onclick=()=>vote('down'); $('all').onchange=build;
document.addEventListener('keydown',e=>{ const typing=document.activeElement===$('note');
  if(typing){ const k=e.key==='ArrowRight'?'up':e.key==='ArrowLeft'?'down':'';
    if(k&&k===armed&&$('note').value===armedText){ e.preventDefault(); armed=''; next(k); return; }
    if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); const c=list[i]; armed=''; next(c&&c.vote||''); } else if(e.key==='Escape') $('note').blur(); return; }
  if(e.key==='ArrowRight') vote('up'); else if(e.key==='ArrowLeft') vote('down');
  else if(e.key==='ArrowDown'||e.key===' '){ e.preventDefault(); next(''); } else if(e.key==='ArrowUp'){ saveNote().then(()=>{ i=Math.max(i-1,0); show(); }); }
  else if(e.key==='Enter'){ const c=list[i]; next(c&&c.vote==='down'?'down':''); } });
build();
</script>"""


def _marks(d: Path) -> list:
    f = d / "marks.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))["marks"] if f.exists() else []
    except Exception:  # noqa: BLE001
        return []


def build_review() -> str:
    cards = []
    for png in ROOT.glob("*/*/rounds/r[0-9][0-9]/*/render.png"):
        d = png.parent
        rel = d.relative_to(ROOT).as_posix()
        if not CAND.match(rel):
            continue
        domain, slug = rel.split("/")[:2]
        fb, vf = d / "feedback.md", d / "vote.txt"
        cards.append({
            "dir": rel, "title": _heading(domain, slug), "round": d.parent.name, "line": d.name,
            "verdict": _verdict(d), "m": int(png.stat().st_mtime),
            "vote": vf.read_text(encoding="utf-8").strip() if vf.exists() else "",
            "text": fb.read_text(encoding="utf-8").rstrip() if fb.exists() else "",
            "marks": _marks(d),
        })
    cards.sort(key=lambda c: -c["m"])  # newest renders first
    return REVIEW.replace("__DATA__", json.dumps(cards).replace("</", "<\\/"))


RANK = """<!doctype html><meta charset=utf-8><title>Studio ranking</title><style>
body{margin:0;background:#141414;color:#ddd;font:14px/1.4 -apple-system,sans-serif}
header{position:sticky;top:0;z-index:5;background:#141414f2;border-bottom:1px solid #333;padding:10px 18px;display:flex;gap:18px;align-items:baseline}
header b{color:#fff} header span{color:#999;font-size:12px;flex:1} header a{color:#9bf;font-size:12px} #st{flex:none;color:#7c7} #st.err{color:#e66}
section{padding:10px 18px 12px;border-bottom:1px solid #262626} section.over{background:#1d2430}
h2{font-size:14px;margin:0 0 6px;color:#fff;cursor:grab;user-select:none} h2 small{color:#888;font-weight:400;margin-left:8px} h2 i{color:#666;font-style:normal;margin-right:8px}
.row{display:flex;gap:10px;overflow-x:auto;padding:2px 2px 8px}
.c{position:relative;flex:0 0 250px;background:#222;border-radius:6px;padding:5px;cursor:grab;user-select:none;border:2px solid transparent}
.c img{width:100%;aspect-ratio:297/210;display:block;background:#fff;border-radius:3px;pointer-events:none}
.c p{margin:4px 2px 0;font-size:12px;color:#aaa;white-space:nowrap;overflow:hidden;text-overflow:ellipsis} .c p b{color:#fff}
.c .n{position:absolute;left:9px;top:9px;background:#111c;color:#fff;border-radius:10px;min-width:20px;text-align:center;font-size:12px;padding:1px 4px}
.c .new{position:absolute;right:9px;top:9px;background:#26c;color:#fff;border-radius:3px;font-size:11px;padding:1px 6px}
.c.up{border-color:#2f7d4a} .c.down{border-color:#7d3030} .c.down img{opacity:.55} .c.drag{opacity:.35}
.c:first-child{background:#2c2a1c} .c:first-child .n{background:#c90;color:#000}
.c button{position:absolute;right:8px;bottom:26px;display:none;background:#111d;color:#fff;border:1px solid #666;border-radius:4px;font-size:11px;padding:2px 7px;cursor:pointer} .c:hover button{display:block} .c:first-child button{display:none}
#big{position:fixed;inset:0;background:#000e;display:none;z-index:9;align-items:center;justify-content:center;flex-direction:column;gap:8px} #big.on{display:flex}
#big img{max-width:96vw;max-height:90vh;background:#fff} #big p{margin:0;color:#ccc;font-size:12px}
</style><header><b>Order by preference</b><span>One row per piece. Drag your favourite to the left. Click a picture to see it large (&larr; &rarr; to compare). Drag a title to move the whole row.</span><span id=st></span><a href="/review">one at a time</a><a href="/">grid view</a></header>
<main id=m></main><div id=big><img><p></p></div><script>
const DATA=__DATA__, m=document.getElementById('m'), st=document.getElementById('st'), big=document.getElementById('big');
const el=(t,c,x)=>{ const e=document.createElement(t); if(c) e.className=c; if(x!==undefined) e.textContent=x; return e; };
function save(b){ st.className=''; st.textContent='saving…'; fetch('/rank',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)})
  .then(r=>{ if(!r.ok) throw 0; st.textContent='saved'; }).catch(()=>{ st.className='err'; st.textContent='not saved: is the server still running?'; }); }
let card=null, sec=null, before='';
const keys=row=>[...row.children].map(c=>c.dataset.k);
function number(row){ [...row.children].forEach((c,i)=>c.querySelector('.n').textContent=i+1); }
function saveRow(s){ const row=s.querySelector('.row'); row.querySelectorAll('.new').forEach(x=>x.remove()); number(row); save({piece:s.dataset.p,order:keys(row)}); }
DATA.forEach(p=>{
  const s=el('section'); s.dataset.p=p.piece; const h=el('h2'); h.draggable=true; h.append(el('i','','☰'),p.title); h.append(el('small','',p.cards.length+' versions')); s.append(h);
  const row=el('div','row'); s.append(row);
  p.cards.forEach(c=>{ const d=el('div','c '+c.vote); d.draggable=true; d.dataset.k=c.k; d.dataset.src='/'+p.piece+'/rounds/'+c.k+'/render.png?m='+c.m; d.title=c.text||'';
    const im=el('img'); im.loading='lazy'; im.src='/thumb/'+p.piece+'/rounds/'+c.k+'?m='+c.m; d.append(im, el('span','n'));
    if(c.fresh) d.append(el('span','new','new'));
    const q=el('p'); q.append(el('b','',c.k.replace('/',' · ')), (c.vote==='up'?' 👍':c.vote==='down'?' 👎':'')+(c.text?' '+c.text:'')); d.append(q);
    const b=el('button','','to first'); b.onclick=e=>{ e.stopPropagation(); row.prepend(d); row.scrollLeft=0; saveRow(s); }; d.append(b);
    d.onclick=()=>show(d);
    d.addEventListener('dragstart',e=>{ e.stopPropagation(); card=d; before=keys(row).join(); e.dataTransfer.effectAllowed='move'; e.dataTransfer.setData('text/plain',c.k); setTimeout(()=>d.classList.add('drag')); });
    d.addEventListener('dragend',()=>{ d.classList.remove('drag'); card=null; if(keys(row).join()!==before) saveRow(s); });
    row.append(d); });
  row.addEventListener('dragover',e=>{ if(!card||card.parentNode!==row) return; e.preventDefault();
    const r=row.getBoundingClientRect(); if(e.clientX<r.left+70) row.scrollLeft-=18; else if(e.clientX>r.right-70) row.scrollLeft+=18;
    const nxt=[...row.children].find(c=>{ if(c===card) return false; const b=c.getBoundingClientRect(); return e.clientX<b.left+b.width/2; });
    if(nxt!==card.nextElementSibling||!nxt) row.insertBefore(card,nxt||null); number(row); });
  row.addEventListener('drop',e=>e.preventDefault());
  h.addEventListener('dragstart',e=>{ sec=s; e.dataTransfer.effectAllowed='move'; e.dataTransfer.setData('text/plain',p.piece); });
  h.addEventListener('dragend',()=>{ sec=null; document.querySelectorAll('.over').forEach(x=>x.classList.remove('over')); save({rows:[...m.children].map(x=>x.dataset.p)}); });
  s.addEventListener('dragover',e=>{ if(!sec||sec===s) return; e.preventDefault(); const b=s.getBoundingClientRect(); m.insertBefore(sec, e.clientY<b.top+b.height/2?s:s.nextSibling); });
  s.addEventListener('drop',e=>e.preventDefault());
  number(row); m.append(s); });
let cur=null; function show(d){ cur=d; big.className='on'; big.firstChild.src=d.dataset.src; big.lastChild.textContent=d.closest('section').querySelector('h2').childNodes[1].textContent+' · '+d.dataset.k.replace('/',' · ')+' · place '+d.querySelector('.n').textContent+(d.title?' · '+d.title:''); }
big.onclick=()=>{ big.className=''; cur=null; };
document.addEventListener('keydown',e=>{ if(!cur) return; if(e.key==='Escape') big.onclick(); const n=e.key==='ArrowRight'?cur.nextElementSibling:e.key==='ArrowLeft'?cur.previousElementSibling:null; if(n) show(n); });
</script>"""


FINAL = """<!doctype html><meta charset=utf-8><title>Final catalogue</title><style>
*{box-sizing:border-box} body{margin:0;background:#1b1b1b;color:#ddd;font:14px/1.45 -apple-system,sans-serif}
header{position:sticky;top:0;z-index:5;background:#111;padding:12px 20px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;border-bottom:1px solid #333}
header b{font-size:16px;color:#fff} header span{color:#999} #n{color:#fff;background:#2f7d4a;border-radius:12px;padding:3px 12px} #st{color:#7c7} #st.err{color:#f66}
header a{color:#8af} header a:first-of-type{margin-left:auto} header button{background:#333;color:#eee;border:1px solid #666;border-radius:4px;padding:5px 12px;font-size:13px;cursor:pointer}
section{padding:14px 20px;border-bottom:1px solid #2c2c2c} h2{font-size:15px;margin:0 0 8px;color:#fff} h2 small{color:#888;font-weight:400;margin-left:10px}
section.none h2 small{color:#c96} .row{display:flex;gap:12px;overflow-x:auto;padding-bottom:6px}
.c{flex:0 0 330px;background:#262626;border:3px solid #333;border-radius:7px;padding:7px} .c img{width:100%;display:block;border-radius:3px;background:#fff;cursor:zoom-in}
.c.on{border-color:#3fae68;background:#20342a}
.c label{display:flex;gap:9px;align-items:center;padding:8px 2px 2px;cursor:pointer;color:#ccc} .c input{width:22px;height:22px;accent-color:#3fae68;cursor:pointer} .c em{margin-left:auto;font-style:normal;font-size:11px;color:#fc6}
body.only .c:not(.on),body.only section.none{display:none}
#big{position:fixed;inset:0;background:#000e;display:none;z-index:9;align-items:center;justify-content:center;flex-direction:column;gap:10px} #big.show{display:flex}
#big img{max-width:96vw;max-height:86vh;background:#fff} #big p{margin:0;color:#ddd}
</style><header><b>Tick the final catalogue</b><span id=n></span><span>Tick as many versions as you like, or none. Click a picture to see it large.</span><span id=st></span><a href="/rank">order</a><a href="/review">one at a time</a><button id=only>Show only ticked</button></header>
<main id=m></main><div id=big><img><p></p></div><script>
const DATA=__DATA__, $=i=>document.getElementById(i), m=$('m'), st=$('st'), big=$('big');
const el=(t,c,x)=>{ const e=document.createElement(t); if(c) e.className=c; if(x!==undefined) e.textContent=x; return e; };
let queue=Promise.resolve();
function save(key,on,box){ st.className=''; st.textContent='saving\u2026';
  queue=queue.then(()=>fetch('/final',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dir:key,on})}))
  .then(r=>{ if(!r.ok) throw 0; st.textContent='saved'; }).catch(()=>{ box.checked=!on; paint(); st.className='err'; st.textContent='not saved: is the server still running?'; }); }
function paint(){ let k=0,p=0; document.querySelectorAll('section').forEach(s=>{ let q=0; s.querySelectorAll('.c').forEach(c=>{ const on=c.querySelector('input').checked; c.classList.toggle('on',on); q+=on; });
  s.classList.toggle('none',!q); s.querySelector('small').textContent=q?q+' ticked':'not in the catalogue'; k+=q; p+=q>0; }); $('n').textContent=k+' ticked, '+p+' posters'; if(cur) cap(); }
let cur=null;
const cap=()=>big.lastChild.textContent=cur.dataset.t+(cur.querySelector('input').checked?'  \u2713 in the catalogue':'')+'   (space: tick, arrows: next version, Esc: close)';
function show(c){ cur=c; big.className='show'; big.firstChild.src=c.dataset.src; cap(); }
DATA.forEach(p=>{ const s=el('section'), h=el('h2','',p.title), row=el('div','row'); h.append(el('small')); s.append(h,row);
  p.cards.forEach(c=>{ const key=p.piece+'/rounds/'+c.k, d=el('div','c'); d.dataset.src='/'+key+'/render.png?m='+c.m; d.dataset.t=p.title+' '+c.k.replace('/',' \u00b7 ');
    const im=el('img'); im.loading='lazy'; im.src='/thumb/'+key+'?m='+c.m; im.onclick=()=>show(d);
    const l=el('label'), b=el('input'); b.type='checkbox'; b.checked=c.final; b.onchange=()=>{ paint(); save(key,b.checked,b); };
    l.append(b, el('span','',c.k.replace('/',' \u00b7 '))); if(c.pick) l.append(el('em','','suggested')); d.append(im,l); row.append(d); }); m.append(s); });
paint(); $('only').onclick=()=>{ const o=document.body.classList.toggle('only'); $('only').textContent=o?'Show everything':'Show only ticked'; };
const close=()=>{ big.className=''; cur=null; }; big.onclick=close;
document.addEventListener('keydown',e=>{ if(!cur) return; if(e.key==='Escape') return close(); if(e.key===' '){ e.preventDefault(); cur.querySelector('input').click(); return; }
  const n=e.key==='ArrowRight'?cur.nextElementSibling:e.key==='ArrowLeft'?cur.previousElementSibling:null; if(n) show(n); });
</script>"""


def _json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
    except Exception:  # noqa: BLE001
        return default


def _rows() -> list[dict]:
    pieces: dict[str, list[dict]] = {}
    for png in ROOT.glob("*/*/rounds/r[0-9][0-9]/*/render.png"):
        d = png.parent
        if not CAND.match(d.relative_to(ROOT).as_posix()):
            continue
        fb, vf = d / "feedback.md", d / "vote.txt"
        pieces.setdefault(d.parents[2].relative_to(ROOT).as_posix(), []).append({
            "k": f"{d.parent.name}/{d.name}", "m": int(png.stat().st_mtime),
            "vote": vf.read_text(encoding="utf-8").strip() if vf.exists() else "",
            "text": " ".join(fb.read_text(encoding="utf-8").split()) if fb.exists() else "",
        })
    rows = []
    for piece, cards in pieces.items():
        order = _json(ROOT / piece / "ranking.json", {}).get("order", [])
        for c in cards:
            c["fresh"] = bool(order) and c["k"] not in order
        cards.sort(key=lambda c: c["k"], reverse=True)          # newest round first ...
        if order:                                               # ... new renders ahead of the owner's order
            cards.sort(key=lambda c: order.index(c["k"]) if c["k"] in order else -1)
        else:                                                   # no order yet: thumbs up, no vote, thumbs down
            cards.sort(key=lambda c: {"up": 0, "": 1}.get(c["vote"], 2))
        rows.append({"piece": piece, "title": _heading(*piece.split("/")), "cards": cards})
    saved = _json(ROOT / "ranking.json", {}).get("rows", [])
    rows.sort(key=lambda r: -max(c["m"] for c in r["cards"]))
    rows.sort(key=lambda r: saved.index(r["piece"]) if r["piece"] in saved else -1)
    return rows


def build_rank() -> str:
    return RANK.replace("__DATA__", json.dumps(_rows()).replace("</", "<\\/"))


def build_final() -> str:
    """Every version of every piece with a tick box; the suggested ones come first in their row."""
    ticked, rows = set(_json(ROOT / "final.json", {}).get("final", [])), _rows()
    for r in rows:
        cards = r["cards"]
        ranked = (ROOT / r["piece"] / "ranking.json").exists()
        liked = [c for c in cards if c["vote"] == "up"]
        newest = max((c["k"][:3] for c in cards), default="")
        # a liked version newer than the ranking, else the first ranked, else the liked ones of the newest round
        pick = ([c for c in liked if c["fresh"]][:1] or cards[:1]) if ranked else [c for c in liked if c["k"][:3] == newest]
        for c in cards:
            c["pick"], c["final"] = c in pick, f"{r['piece']}/rounds/{c['k']}" in ticked
        cards.sort(key=lambda c: not c["pick"])
    rows.sort(key=lambda r: not any(c["pick"] for c in r["cards"]))      # posters without a liked newest version last
    return FINAL.replace("__DATA__", json.dumps(rows).replace("</", "<\\/"))


def thumb(rel: str) -> bytes:
    from PIL import Image

    src = ROOT / rel / "render.png"
    out = THUMBS / f"{rel.replace('/', '_')}_{int(src.stat().st_mtime)}.jpg"
    if not out.exists():
        THUMBS.mkdir(parents=True, exist_ok=True)
        im = Image.open(src).convert("RGB")
        im.thumbnail((640, 640), Image.LANCZOS)
        im.save(out, quality=86)
    return out.read_bytes()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        route = self.path.split("?")[0]
        if route.startswith("/thumb/"):
            rel = route[len("/thumb/"):]
            if not CAND.match(rel) or not (ROOT / rel / "render.png").is_file():
                self.send_error(404)
                return
            body = thumb(rel)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(body)
            return
        if route in ("/", "/index.html", "/review", "/rank", "/final"):
            body = {"/review": build_review, "/rank": build_rank, "/final": build_final}.get(route, build_page)().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    @staticmethod
    def _rank(data: dict) -> None:
        if "rows" in data:
            rows = [str(p) for p in data["rows"]]
            if not all(PIECE.match(p) and (ROOT / p / "rounds").is_dir() for p in rows):
                raise ValueError("bad row")
            (ROOT / "ranking.json").write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
            return
        piece, order = str(data["piece"]), [str(k) for k in data["order"]]
        if not PIECE.match(piece) or not all(
            CAND.match(f"{piece}/rounds/{k}") and (ROOT / piece / "rounds" / k / "render.png").is_file() for k in order
        ):
            raise ValueError("bad order")
        (ROOT / piece / "ranking.json").write_text(json.dumps({"best_first": True, "order": order}, indent=1), encoding="utf-8")

    @staticmethod
    def _final(data: dict) -> None:
        rel = str(data["dir"])
        if not CAND.match(rel) or not (ROOT / rel / "render.png").is_file():
            raise ValueError("bad candidate folder")
        with FINAL_LOCK:                                        # two ticks may arrive at once
            keep = [k for k in _json(ROOT / "final.json", {}).get("final", []) if k != rel] + ([rel] if data["on"] else [])
            (ROOT / "final.json").write_text(json.dumps({"final": sorted(keep)}, indent=1), encoding="utf-8")

    def do_POST(self):
        if self.path not in ("/feedback", "/vote", "/marks", "/rank", "/final"):
            self.send_error(404)
            return
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            if self.path in ("/rank", "/final"):
                (self._rank if self.path == "/rank" else self._final)(data)
                self.send_response(204)
                self.end_headers()
                return
            rel = str(data["dir"])
            d = (ROOT / rel).resolve()
            if not CAND.match(rel) or ROOT not in d.parents or not d.is_dir():
                raise ValueError("bad candidate folder")
            if self.path == "/marks":
                marks = []
                for m in list(data["marks"])[:40]:
                    x, y, w, h = (min(1.0, max(0.0, float(m[k]))) for k in ("x", "y", "w", "h"))
                    marks.append({
                        "x": round(x, 4), "y": round(y, 4), "w": round(w, 4), "h": round(h, 4),
                        "note": str(m.get("note", ""))[:400],
                        # the render is the whole A4 landscape sheet: millimetres from its top-left corner
                        "mm": {"x0": round(x * 297, 1), "y0": round(y * 210, 1), "x1": round((x + w) * 297, 1), "y1": round((y + h) * 210, 1)},
                    })
                mf = d / "marks.json"
                if marks:
                    mf.write_text(json.dumps({"sheet_mm": [297, 210], "origin": "top-left", "marks": marks}, indent=1), encoding="utf-8")
                elif mf.exists():
                    mf.unlink()
                self.send_response(204)
                self.end_headers()
                return
            if self.path == "/vote":
                vote = str(data["vote"])
                if vote not in ("up", "down", ""):
                    raise ValueError("bad vote")
                vf = d / "vote.txt"
                if vote:
                    vf.write_text(vote + "\n", encoding="utf-8")
                elif vf.exists():
                    vf.unlink()
                self.send_response(204)
                self.end_headers()
                return
            text = str(data["text"])
            fb = d / "feedback.md"
            if text.strip():
                fb.write_text(text.rstrip() + "\n", encoding="utf-8")
            elif fb.exists():
                fb.unlink()
        except Exception as e:  # noqa: BLE001
            self.send_error(400, str(e))
            return
        self.send_response(204)
        self.end_headers()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"studio review at {url}  (Ctrl-C to stop)", flush=True)
    if not args.no_open:
        subprocess.run(["open", url], check=False)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
