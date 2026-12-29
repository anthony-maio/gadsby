"""Build a standalone HTML comparison of the parent and DPO sentence editors."""

import json
from pathlib import Path

from open_detector_probe import RESULTS, digest, read
from sentence_r2_view import review

RUNS = Path(__file__).resolve().parents[3] / "runs"
PARENT = "sentence-forced-1217"
TRAINED = "sentence-reward-1217"
OUT = RESULTS / TRAINED


def load_run(work, results):
    reviews = json.loads((results / "reviews.json").read_text(encoding="utf-8-sig"))
    scores = {}
    for row in read(results / "smaug.jsonl"):
        h = row["sha256"]
        if h in scores or row.get("short") or row.get("truncated"):
            raise ValueError(f"Duplicate or incomplete Smaug result for {h}")
        scores[h] = {"verdict": row["verdict"], "marked": row["marked_score"]}

    cases = {}
    for row in read(work / "outputs.jsonl"):
        key, h, case_id = row["key"], row["sha256"], row["id"]
        if (
            case_id in cases
            or digest(row["left"] + row["before"] + row["right"]) != key
            or row["text"] != row["left"] + row["after"] + row["right"]
            or digest(row["text"]) != h
        ):
            raise ValueError(f"Duplicate ID or mismatched text for {case_id} in {work}")
        source = {k: row[k] for k in ("id", "key", "left", "before", "right", "index")}
        source.update({k: row.get(k) for k in ("source", "generator")})
        result = {"after": row["after"], **scores[h]}
        if row["decision"] == "edit":
            saved = reviews[row["blind"]]
            verdict = review(saved["votes"])
            if any(verdict[k] != saved[k] for k in ("meaning", "preference")):
                raise ValueError(f"Inconsistent review for {case_id} in {results}")
            result.update(verdict)
        elif h == key:
            result.update(meaning="unrated", preference="unrated", votes=[])
        else:
            raise ValueError(f"Missing review for a changed sentence in {case_id}")
        cases[case_id] = (source, result)
    return cases, scores


def load_cases(baseline=PARENT, treatment=TRAINED):
    parent, scores = load_run(RUNS / baseline, RESULTS / baseline)
    trained, _ = load_run(RUNS / treatment / "eval", RESULTS / treatment / "eval")
    if len(parent) != 55 or parent.keys() != trained.keys():
        raise ValueError("Expected the same 55 held-out IDs in both runs")
    cases = []
    for case_id, (source, a) in parent.items():
        target, b = trained[case_id]
        if source != target:
            raise ValueError(f"Inputs or marked positions differ for {case_id}")
        cases.append(
            {
                **source,
                "original": scores[source["key"]],
                "parent": a,
                "trained": b,
                "identical": a["after"] == b["after"],
                "points": 100 * (b["marked"] - a["marked"]),
            }
        )
    return cases


def render(cases, page=None):
    payload = json.dumps(cases, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return (page or PAGE).replace("__CASES__", payload)


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Gadsby | Parent and DPO editors</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f4ef;color:#182c31;font:16px/1.5 system-ui,sans-serif}
main{max-width:1240px;margin:auto;padding:30px 4vw 90px}
header{border-top:5px solid #1b6058;padding-top:20px}
h1{font:normal clamp(32px,4vw,48px)/1.1 Georgia,serif;margin:10px 0}
p{margin:.3em 0 .7em}
header p{max-width:910px}
small,h2{font:650 12px/1.5 system-ui;letter-spacing:.07em;text-transform:uppercase;color:#486468;margin:0}
details{font-size:14px;color:#354f51;margin:10px 0 0}
summary{cursor:pointer;color:#1b6058;font-weight:600}
summary:hover{text-decoration:underline}
#totals{margin-top:20px;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1px;background:#d2d9d5;border:1px solid #d2d9d5}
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
.change{color:#12433e;font-weight:600;font-size:14px}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px;margin:14px 0}
.pair>div{border-top:2px solid #98b9b4;padding-top:10px;display:flex;flex-direction:column}
.pair>div:last-child{border-color:#1b6058}
.sentence,.context{font:21px/1.48 Georgia,serif;white-space:pre-wrap}
.context{font-size:17px}
mark{background:#f9edbc;color:#182c31}
.score{margin-top:auto;font-size:14px;font-variant-numeric:tabular-nums;background:#f1f5f3;padding:9px;color:#365457}
.score b{color:#182c31}
.tag{display:inline-block;margin:5px 5px 0 0;border-radius:4px;padding:3px 7px;font-size:13px;color:#344f51;background:#edf2ef}
.pass,.better{background:#dff3e8;color:#17543b}
.fail,.worse{background:#fce5df;color:#8b2916}
.borderline{background:#fff1d4;color:#6a4711}
ol{padding-left:20px;margin:0}li{margin:8px 0}
@media(max-width:1050px){form{position:static}#totals{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:700px){
 main{padding:16px 3vw 60px}article{padding:14px}
 form{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 .search{grid-column:span 2;min-width:0}select,input,button{font-size:14px}
 .pair{grid-template-columns:1fr;gap:14px}.sentence{font-size:19px}
 #totals div{padding:9px}#totals b{font-size:16px}
}
</style>
<main>
<header>
<small>Gadsby / Qwen3-1.7B / Direct preference optimization</small>
<h1>Did preference training improve the edits?</h1>
<p>The parent editor and its DPO-trained version rewrote the same marked sentence in each of
55 passages. Three model reviewers rated each edit against the original. The middle vote
determines each rating. A preference of "better" means the reviewers preferred that edit to
the original sentence.</p>
<details><summary>How to read the differences</summary>
<p>Smaug labels the whole document. The marked score averages the probability of AI-assisted
or AI-generated text over the marked tokens before voting. The change in percentage points is
100 times the DPO score minus 100 times the parent score. A negative number means the marked
score fell. Check the meaning and preference ratings separately.</p>
<p>Meaning runs from fail to borderline to pass. Preference runs from worse to tie to better.
The filters compare those ratings across editors. The summary covers all 55 passages.</p>
<p>The joint target requires a meaning pass and a marked score at least 0.10 percentage point
below the original. The two joint filters compare each model against the original passage.</p>
</details>
</header>
<div id="totals" aria-label="Summary for all passages"></div>
<form id="filters">
<label>Rewrites<select id="text"><option value="">All rewrites</option>
<option value="different">Changed</option><option value="same">Identical</option></select></label>
<label>Meaning<select id="meaning"><option value="">All ratings</option>
<option value="fail">DPO changed meaning</option><option value="borderline">DPO borderline</option>
<option value="pass">DPO passed</option><option value="newfail">New DPO failure</option>
<option value="parentfail">Parent failed</option><option value="up">Rating improved</option>
<option value="down">Rating declined</option><option value="same">Same rating</option></select></label>
<label>Preference<select id="preference"><option value="">All ratings</option>
<option value="better">DPO better</option><option value="tie">DPO tied</option>
<option value="worse">DPO worse</option><option value="up">Rating improved</option>
<option value="down">Rating declined</option><option value="same">Same rating</option></select></label>
<label>Smaug<select id="smaug"><option value="">All scores</option>
<option value="trained">DPO met joint target</option><option value="parent">Parent met joint target</option>
<option value="lower">Score fell</option><option value="higher">Score rose</option>
<option value="same">Same score</option><option value="verdict">Verdict changed</option></select></label>
<label class="search">Find text or ID<input id="query" type="search" placeholder="Search passages"></label>
<button type="reset">Reset</button>
</form>
<div id="count" role="status"></div><div id="results"></div>
</main>
<script>
const cases = __CASES__.sort((a,b)=>Math.abs(b.points)-Math.abs(a.points));
const joint = (c,arm) => c[arm].meaning==='pass' && (c.original.marked-c[arm].marked)*100>=0.1;
const byId = id => document.getElementById(id);
const esc = x => String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const signed = n => (n>0?'+':'')+Number(n.toPrecision(5));
const names = {parent:'Parent',trained:'DPO'};
const scales = {meaning:['fail','borderline','pass'], preference:['worse','tie','better']};
function totals() {
  const n = test => cases.filter(test).length;
  const card = (title, figure, note) =>
    '<div><small>'+title+'</small><b>'+figure+'</b>'+note+'</div>';
  const same = n(c=>c.identical);
  const median = cases.map(c=>c.points).sort((a,b)=>a-b)[Math.floor(cases.length/2)];
  const count = (arm,key,label) => n(c=>c[arm][key]===label);
  const counts = (key,label) =>
    count('parent',key,label)+' parent / '+count('trained',key,label)+' DPO';
  byId('totals').innerHTML =
    card('Rewrites',(cases.length-same)+' changed',same+' identical')+
    card('Median change',signed(median)+' points',n(c=>c.points<0)+' lower / '+n(c=>c.points>0)+' higher')+
    card('Meaning passed',counts('meaning','pass'),n(c=>c.trained.meaning==='fail')+' DPO failures')+
    card('Joint target',n(c=>joint(c,'parent'))+' parent / '+n(c=>joint(c,'trained'))+' DPO',
      'Meaning pass and score down 0.10 points or more');
}
function score(r) {
  return '<div class="score">Smaug verdict <b>'+esc(r.verdict)+
    '</b> / Marked score <b>'+(r.marked*100).toFixed(3)+'%</b></div>';
}
function context(c,text) {
  return '<p class="context">'+esc(c.left)+'<mark>'+esc(text)+'</mark>'+esc(c.right)+'</p>';
}
function notes(r) {
  if (!r.votes.length) return '<p>Unchanged input. No review.</p>';
  return '<ol>'+r.votes.map(([m,p,reason]) =>
    '<li><b>'+esc(m)+' / '+esc(p)+'</b> '+esc(reason)+'</li>').join('')+'</ol>';
}
function panel(r) {
  const badge = (title,value) => '<span class="tag '+value+'">'+title+' '+esc(value)+'</span>';
  return '<div>'+badge('Meaning',r.meaning)+badge('Preference',r.preference)+'</div>'+
    '<p class="sentence">'+esc(r.after)+'</p>'+score(r);
}
function article(c) {
  const info = [c.id,c.source,c.generator].filter(Boolean).map(esc).join(' / ');
  const pair = content => '<div class="pair">'+Object.keys(names).map(arm=>
    '<div><h2>'+names[arm]+'</h2>'+content(c[arm])+'</div>').join('')+'</div>';
  const change = (c.identical?'Identical':'Changed')+' rewrites / DPO minus parent '+
    signed(c.points)+' points';
  return '<article><div class="heading"><small>Original / '+info+'</small>'+
    '<span class="change">'+change+'</span></div>'+
    '<p class="sentence">'+esc(c.before)+'</p>'+score(c.original)+pair(panel)+
    '<details><summary>All model reviews</summary>'+pair(notes)+'</details>'+
    '<details><summary>Full passages in context</summary><h2>Original</h2>'+context(c,c.before)+
    pair(r=>context(c,r.after))+'</details></article>';
}
function matchesRating(c,key,filter) {
  const a = c.parent[key], b = c.trained[key];
  if (!filter || filter===b) return true;
  if (filter==='parentfail') return a==='fail';
  if (filter==='newfail') return b==='fail' && a!=='fail';
  if (!scales[key].includes(a) || !scales[key].includes(b)) return false;
  const diff = scales[key].indexOf(b) - scales[key].indexOf(a);
  return filter===(diff>0?'up':diff<0?'down':'same');
}
function render() {
  const val = id => byId(id).value;
  const q = val('query').trim().toLowerCase();
  const shown = cases.filter(c=>{
    if (val('text') && val('text')!==(c.identical?'same':'different')) return false;
    if (Object.keys(scales).some(k=>!matchesRating(c,k,val(k)))) return false;
    if (['parent','trained'].includes(val('smaug'))) {
      if (!joint(c,val('smaug'))) return false;
    } else if (val('smaug')==='verdict') {
      if (c.parent.verdict===c.trained.verdict) return false;
    } else if (val('smaug') && val('smaug')!==(c.points<0?'lower':c.points>0?'higher':'same')) return false;
    return !q || [c.id,c.source,c.generator,c.before,c.parent.after,c.trained.after,c.left,c.right]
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
