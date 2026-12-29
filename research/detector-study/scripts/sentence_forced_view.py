"""Build an offline comparison of 55 mandatory sentence rewrites and their originals."""

import json
from pathlib import Path

from open_detector_probe import RESULTS, digest, read
from sentence_r2_view import review

WORK = Path(__file__).resolve().parents[3] / "runs/sentence-forced-1217"
OUT = RESULTS / WORK.name


def load_cases(work=WORK, out=OUT):
    ratings = [
        json.loads((work / f"rater{i}.json").read_text(encoding="utf-8-sig")) for i in (1, 2, 3)
    ]
    scores = {}
    for row in read(out / "smaug.jsonl"):
        h = row["sha256"]
        if h in scores or row.get("short") or row.get("truncated"):
            raise ValueError(f"Duplicate or incomplete Smaug result for {h}")
        a, b = row["marked_interval"]
        segments = dict.fromkeys(
            s["label"] for s in row["segments"] if max(a, s["start"]) < min(b, s["end"])
        )
        scores[h] = {
            "verdict": row["verdict"],
            "marked": row["marked_score"],
            "label": ", ".join(s.replace("ai_", "AI ") for s in segments),
        }

    cases = []
    hashes = set()
    blind_ids = set()
    for row in read(work / "outputs.jsonl"):
        key, h, blind = row["key"], row["sha256"], row["blind"]
        if (
            row["arm"] != "forced"
            or row["decision"] != "edit"
            or key == h
            or digest(row["left"] + row["before"] + row["right"]) != key
            or row["text"] != row["left"] + row["after"] + row["right"]
            or digest(row["text"]) != h
        ):
            raise ValueError(f"Inconsistent forced rewrite for {key}")
        hashes.update((key, h))
        blind_ids.add(blind)
        case = {k: row[k] for k in ("id", "left", "before", "after", "right")}
        case.update(
            source=row.get("source"),
            generator=row.get("generator"),
            attempt=row["attempt"],
            original=scores[key],
            rewrite=scores[h],
            **review([r[blind] for r in ratings]),
        )
        cases.append(case)
    if len(cases) != 55 or len(hashes) != 110 or hashes != set(scores):
        raise ValueError("Expected a complete Smaug comparison for 55 distinct pairs")
    if len(blind_ids) != 55 or any(set(r) != blind_ids for r in ratings):
        raise ValueError("Expected three matching sets of 55 blind reviews")
    return cases


def render(cases):
    payload = json.dumps(cases, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__CASES__", payload)


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Gadsby | Mandatory sentence rewrites</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f4ef;color:#182c31;font:16px/1.5 system-ui,sans-serif}
main{max-width:1190px;margin:auto;padding:30px 4vw 90px}
header{border-top:5px solid #1b6058;padding-top:20px}
h1{font:normal clamp(32px,4vw,48px)/1.1 Georgia,serif;margin:10px 0}
p{margin:.3em 0 .7em}
header p{max-width:890px}
small,h2{font:650 12px/1.5 system-ui;letter-spacing:.07em;text-transform:uppercase;color:#486468;margin:0}
details{font-size:14px;color:#354f51;margin:10px 0 0}
summary{cursor:pointer;color:#1b6058;font-weight:600}
summary:hover{text-decoration:underline}
#totals{margin-top:20px;display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:#d2d9d5;border:1px solid #d2d9d5}
#totals div{padding:13px;background:#fff;font-size:13px}
#totals b{display:block;font-size:18px;font-variant-numeric:tabular-nums;margin:3px 0}
form{position:sticky;top:0;background:#f5f4effa;display:flex;align-items:end;flex-wrap:wrap;gap:10px;padding:15px 0;border-bottom:1px solid #cbd5d0}
label{display:grid;gap:4px;font:600 13px system-ui;color:#334c4e}
select,input,button{font:normal 15px system-ui;color:#182c31;padding:8px;background:white;border:1px solid #889e9a;border-radius:4px;max-width:100%;min-width:0}
button{background:#1b6058;color:white;cursor:pointer;padding-inline:14px}
button:hover{background:#12433e}
.search{flex:1;min-width:140px}
#count{color:#17534b;font-weight:600;margin-top:14px;font-size:14px}
article{background:white;border:1px solid #d2d9d5;border-radius:8px;padding:22px;margin:16px 0;overflow-wrap:anywhere}
.heading{display:flex;gap:9px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px;margin:14px 0}
.pair>div{border-top:2px solid #98b9b4;padding-top:10px;display:flex;flex-direction:column}
.pair>div:last-child{border-color:#1b6058}
.sentence,.context{font:21px/1.48 Georgia,serif;white-space:pre-wrap}
.context{font-size:17px}
mark{background:#f9edbc;color:#182c31}
.score{margin-top:auto;font-size:14px;font-variant-numeric:tabular-nums;background:#f1f5f3;padding:9px;color:#365457}
.score b{color:#182c31}
.tag{display:inline-block;margin-left:5px;border-radius:4px;padding:3px 7px;font-size:13px;color:#344f51;background:#edf2ef}
.pass,.better{background:#dff3e8;color:#17543b}
.fail,.worse{background:#fce5df;color:#8b2916}
.borderline{background:#fff1d4;color:#6a4711}
ol{padding-left:20px}li{margin:8px 0}
@media(max-width:940px){form{position:static}#totals{grid-template-columns:repeat(2,1fr)}}
@media(max-width:700px){
 main{padding:16px 3vw 60px}article{padding:14px}
 form{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 .search{grid-column:span 2;min-width:0}select,input,button{font-size:14px}
 .pair{grid-template-columns:1fr;gap:14px}.sentence{font-size:19px}
 #totals div{padding:9px}#totals b{font-size:16px}.tag{margin:0 5px 0 0}
}
</style>
<main>
<header>
<small>Gadsby / Qwen3-1.7B / Mandatory rewrites</small>
<h1>Did the mandatory rewrite improve the sentence?</h1>
<p>The editor had to rewrite one marked sentence in each of 55 passages. Three model reviewers
rated each edit blind. They judged whether the rewrite kept the meaning and whether they preferred
it to the original. Each rating below is the middle of the three votes.</p>
<details><summary>What Smaug measured</summary>
<p>Smaug gives the whole passage a verdict. The marked score averages the model's probability
of AI-assisted or AI-generated text over the tokens in the selected sentence before voting.
Changes are in percentage points (pp). The examples are sorted by the size of the change.
The number can change while the document verdict stays the same. A lower score alone
tells us nothing about whether the rewrite preserved the claim.</p></details>
</header>
<div id="totals" aria-label="Summary for all 55 passages"></div>
<form id="filters">
<label>Faithfulness<select id="meaning"><option value="">All ratings</option><option value="pass">Pass</option><option value="borderline">Borderline</option><option value="fail">Fail</option></select></label>
<label>Preference<select id="preference"><option value="">All ratings</option><option value="better">Better</option><option value="tie">Tie</option><option value="worse">Worse</option></select></label>
<label>Document verdict<select id="verdict"><option value="">All verdicts</option><option value="changed">Changed</option><option value="same">Unchanged</option></select></label>
<label>Marked score<select id="direction"><option value="">All scores</option><option value="lower">Lower</option><option value="higher">Higher</option><option value="same">Unchanged</option></select></label>
<label class="search">Find text or ID<input id="query" type="search" placeholder="Search passages"></label>
<button type="reset">Reset</button>
</form>
<div id="count" role="status"></div><div id="results"></div>
</main>
<script>
const cases = __CASES__.sort((a,b)=>Math.abs(b.rewrite.marked-b.original.marked)-Math.abs(a.rewrite.marked-a.original.marked));
const byId = id => document.getElementById(id);
const esc = x => String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const direction = c => c.rewrite.marked < c.original.marked ? 'lower' :
  c.rewrite.marked > c.original.marked ? 'higher' : 'same';
const verdict = c => c.rewrite.verdict === c.original.verdict ? 'same' : 'changed';
function totals() {
  const n = test => cases.filter(test).length;
  const tally = (key, rating) => n(c => c[key] === rating);
  const card = (title, figure, note) =>
    '<div><small>'+title+'</small><b>'+figure+'</b>'+note+'</div>';
  const passed = tally('meaning','pass'), improved = tally('preference','better');
  const betterPass = n(c => c.meaning === 'pass' && c.preference === 'better');
  const changed = n(c=>verdict(c)==='changed'), lower = n(c=>direction(c)==='lower');
  byId('totals').innerHTML =
    card('Faithfulness',passed+' of '+cases.length+' passed',
      tally('meaning','borderline')+' borderline / '+tally('meaning','fail')+' failed')+
    card('Preference',improved+' better',
      tally('preference','tie')+' tied / '+tally('preference','worse')+' worse')+
    card('Both ratings',betterPass+' passed and rated better','Compared with the original')+
    card('Smaug',changed+' verdict'+(changed===1?'':'s')+' changed',
      lower+' lower / '+n(c=>Math.abs(c.rewrite.marked-c.original.marked)<0.001)+' within 0.1 pp');
}
function side(c, original, full) {
  const sentence = esc(original ? c.before : c.after);
  const score = original ? c.original : c.rewrite;
  const title = '<h2>'+(original?'Original':'Mandatory rewrite / attempt '+c.attempt)+'</h2>';
  const delta = (c.rewrite.marked - c.original.marked)*100;
  const diff = Math.abs(delta)<0.001 ? 'within 0.001 pp' : (delta>0?'+':'')+delta.toFixed(3)+' pp';
  const change = original ? '' : ' ('+diff+')';
  const content = full ?
    '<p class="context">'+esc(c.left)+'<mark>'+sentence+'</mark>'+esc(c.right)+'</p>' :
    '<p class="sentence">'+sentence+'</p><div class="score">Document <b>'+esc(score.verdict)+
    '</b> / Marked span <b>'+esc(score.label)+'</b><br>Smaug score <b>'+(score.marked*100).toFixed(3)+'%</b>'+change+'</div>';
  return '<div>'+title+content+'</div>';
}
function article(c) {
  const info = [c.id,c.source,c.generator].filter(Boolean).map(esc).join(' / ');
  const badge = (title, value) => '<span class="tag '+value+'">'+title+' '+esc(value)+'</span>';
  const pair = full => '<div class="pair">'+side(c,true,full)+side(c,false,full)+'</div>';
  const notes = c.votes.map(([m,p,reason]) =>
    '<li><b>'+esc(m)+' / '+esc(p)+'</b> '+esc(reason)+'</li>').join('');
  return '<article><div class="heading"><small>'+info+'</small><div>'+
    badge('Faithfulness',c.meaning)+badge('Preference',c.preference)+'</div></div>'+
    pair(false)+'<details><summary>Both passages in context</summary>'+pair(true)+'</details>'+
    '<details><summary>All three model reviews</summary><ol>'+notes+'</ol></details></article>';
}
function render() {
  const val = id => byId(id).value;
  const q = val('query').trim().toLowerCase();
  const shown = cases.filter(c=>{
    if (['meaning','preference'].some(k=>val(k) && c[k]!==val(k))) return false;
    if (val('verdict') && verdict(c)!==val('verdict')) return false;
    if (val('direction') && direction(c)!==val('direction')) return false;
    return !q || [c.id,c.source,c.generator,c.left+c.before+c.right,c.left+c.after+c.right]
      .some(t=>String(t ?? '').toLowerCase().includes(q));
  });
  byId('count').textContent = 'Showing '+shown.length+' of '+cases.length+' passages';
  byId('results').innerHTML = shown.map(article).join('') ||
    '<p>No matching passages. Reset the filters to see all rewrites.</p>';
}
byId('filters').oninput = render;
byId('filters').onsubmit = event => event.preventDefault();
byId('filters').onreset = () => setTimeout(render,0);
totals();
render();
</script>
</html>
"""


if __name__ == "__main__":
    destination = OUT / "review.html"
    destination.write_text(render(load_cases()), encoding="utf-8")
    print(destination)
