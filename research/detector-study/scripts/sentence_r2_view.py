"""Build a self-contained comparison of the original and three frozen editor outputs."""

import json
from pathlib import Path
from statistics import median

from open_detector_probe import RESULTS, digest, read

WORK = Path(__file__).resolve().parents[3] / "runs/sentence-r2-1217"
OUT = RESULTS / "sentence-r2-1217"
ARMS = ("base", "prior", "lora")
SCALES = (("fail", "borderline", "pass"), ("worse", "tie", "better"))


def review(votes):
    if len(votes) != 3 or any(len(v) != 3 for v in votes):
        raise ValueError("Expected three votes with meaning, preference and a reason")
    meaning, preference = (
        scale[median([scale.index(v[i]) for v in votes])] for i, scale in enumerate(SCALES)
    )
    return {"meaning": meaning, "preference": preference, "votes": votes}


def load_cases(work=WORK, out=OUT):
    ratings = [
        json.loads((work / f"rater{i}.json").read_text(encoding="utf-8-sig")) for i in (1, 2, 3)
    ]
    raw = {}
    for arm in ARMS:
        path = out / f"{arm}.jsonl"
        if path.exists():
            raw.update({(arm, row["key"]): row["raw"] for row in read(path)})

    smaug = {r["sha256"]: r for r in read(out / "smaug.jsonl")}
    roberta = {r["sha256"]: r for r in read(out / "roberta.jsonl")}
    hosted = out / "pangram.jsonl"
    pangram = {r["sha256"]: r for r in read(hosted)} if hosted.exists() else {}

    def scores(h):
        s, r, p = smaug[h], roberta[h], pangram.get(h, {})
        return {
            "smaug": s["verdict"],
            "marked": s.get("marked_score"),
            "roberta": r["label"],
            "score": r["score"],
            "truncated": r.get("truncated", False),
            "hosted": p.get("label"),
            "version": p.get("version"),
            "fraction": p.get("fraction_ai"),
        }

    cases = {}
    for row in read(work / "outputs.jsonl"):
        key, arm, h = row["key"], row["arm"], row["sha256"]
        if (
            digest(row["left"] + row["before"] + row["right"]) != key
            or digest(row["text"]) != h
            or row["text"] != row["left"] + row["after"] + row["right"]
            or (row["decision"] == "edit") != (key != h)
        ):
            raise ValueError(f"Inconsistent text or decision for {key} / {arm}")
        source = {k: row[k] for k in ("id", "cohort", "left", "before", "right")}
        source.update({k: row.get(k) for k in ("source", "generator")})
        if key not in cases:
            cases[key] = {**source, "scores": scores(key), "arms": {}}
        case = cases[key]
        if any(case[k] != value for k, value in source.items()) or arm in case["arms"]:
            raise ValueError(f"Inconsistent or duplicate input for {key} / {arm}")
        result = {
            "decision": row["decision"],
            "after": row["after"],
            "raw": raw.get((arm, key)),
            "scores": scores(h),
        }
        if row["decision"] == "edit":
            result.update(review([r[row["blind"]] for r in ratings]))
        case["arms"][arm] = result
    if not cases or any(set(c["arms"]) != set(ARMS) for c in cases.values()):
        raise ValueError("Expected one base, prior and lora output per passage")
    return list(cases.values())


def render(cases):
    payload = json.dumps(cases, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__CASES__", payload)


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Gadsby | Round 2 sentence review</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f4ef;color:#182c31;font:16px/1.5 system-ui,sans-serif}
main{max-width:1270px;margin:auto;padding:30px 4vw 90px}
header{border-top:5px solid #1b6058;padding-top:20px}
h1{font:normal clamp(32px,4vw,50px)/1.1 Georgia,serif;margin:10px 0}
p{margin:.3em 0 .7em}
header p{max-width:900px}
small,h2{font:650 12px/1.5 system-ui;letter-spacing:.07em;text-transform:uppercase;color:#486468;margin:0}
details{font-size:14px;color:#354f51;margin:8px 0}
summary{cursor:pointer;color:#1b6058;font-weight:600}
summary:hover{text-decoration:underline}
form{position:sticky;top:0;background:#f5f4effa;display:flex;align-items:end;flex-wrap:wrap;gap:10px;padding:15px 0;border-bottom:1px solid #cbd5d0}
label{display:grid;gap:4px;font:600 13px system-ui;color:#334c4e}
select,input,button{font:normal 15px system-ui;color:#182c31;padding:8px;background:white;border:1px solid #889e9a;border-radius:4px;max-width:100%;min-width:0}
button{background:#1b6058;color:white;cursor:pointer;padding-inline:14px}
button:hover{background:#12433e}
.search{flex:1;min-width:138px}
#summary{color:#17534b;font-weight:600;margin-top:14px;font-size:14px}
article{background:white;border:1px solid #d2d9d5;border-radius:8px;padding:22px;margin:18px 0;overflow-wrap:anywhere}
.id{display:flex;gap:10px;justify-content:space-between;flex-wrap:wrap}
.prose{font:20px/1.48 Georgia,serif;white-space:pre-wrap}
.context,pre{white-space:pre-wrap;font:16px/1.6 Georgia,serif;color:#263b3f}
mark{background:#f9edbc}
section{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin:16px 0}
section>div{border-top:2px solid #98b9b4;padding-top:10px;min-width:0}
section>div:last-child{border-color:#1b6058}
.tag{display:inline-block;margin:6px 4px 0 0;border-radius:4px;padding:3px 7px;font-size:13px;color:#344f51;background:#edf2ef}
.pass,.better{background:#dff3e8;color:#17543b}
.fail,.worse{background:#fce5df;color:#8b2916}
.borderline,.missing{background:#fff1d4;color:#6a4711}
ol{padding-left:20px}li{margin:7px 0}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:6px;text-align:left;border-bottom:1px solid #e2e8e5}
thead th{background:#eff3f1;color:#365457}
td span{color:#476268;margin-left:.45em}
@media(max-width:940px){form{position:static}section{grid-template-columns:1fr;gap:14px}}
@media(max-width:620px){
 main{padding:16px 3vw 60px}article{padding:12px}form{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 .search{grid-column:span 2;min-width:0}select,input,button{font-size:14px}
 table{font-size:12px;table-layout:fixed}th,td{padding:5px 2px}td span{display:block;margin:0}
 th:first-child{width:19%}.prose{font-size:18px}
}
</style>
<main>
<header>
<small>Gadsby / Qwen3-1.7B / Round 2</small>
<h1>What changed in the second round?</h1>
<p>Each model saw the same passage and the same marked sentence. Pick a model to filter its edits.
The other two outputs stay beside it for comparison.</p>
<details><summary>How to read the reviews and scores</summary>
<p>Three blinded model reviewers compared each distinct edit with its original. Meaning and preference
each use the middle rating. A better edit can still change the meaning. Unchanged sentences have no review.
Invalid replies and edits outside the marked span leave the sentence as it was.</p>
<p>Each detector gives a document label. Smaug's number is the marked span's mean probability of
AI-assisted or AI-generated text before voting. Hosted Pangram reports the fraction of the passage
classified as AI-generated. Open RoBERTa reports a weighted editing score. The three scales differ.
Missing hosted results stay unavailable, even when the other detectors agree.</p>
</details>
</header>
<form id="filters">
<label>Passages<select id="cohort"><option value="generated">Generated</option><option value="control">Controls</option></select></label>
<label>Filter model<select id="arm"><option value="lora">Round 2</option><option value="prior">Round 1</option><option value="base">Base</option></select></label>
<label>Action<select id="action"><option value="">All actions</option><option value="edit">Changed</option><option value="same">Unchanged</option><option value="rejected">Rejected</option></select></label>
<label>Meaning<select id="meaning"><option value="">All ratings</option><option value="pass">Pass</option><option value="borderline">Borderline</option><option value="fail">Fail</option></select></label>
<label>Preference<select id="preference"><option value="">All ratings</option><option value="better">Better</option><option value="tie">Tie</option><option value="worse">Worse</option></select></label>
<label class="search">Find text or ID<input id="query" type="search" placeholder="Search passages"></label>
<button type="reset">Reset</button>
</form>
<div id="summary" role="status"></div><div id="results"></div>
</main>
<script>
const cases = __CASES__;
const names = {base:'Base', prior:'Round 1', lora:'Round 2'};
const actions = {keep:'KEEP', copy:'Copied', invalid:'Rejected invalid reply', scope:'Rejected extra text'};
const byId = id => document.getElementById(id);
const esc = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const number = n => Number.isFinite(n) ? '<span>'+n.toPrecision(5)+'</span>' : '';
const both = c => c.scores.smaug === 'AI' && c.scores.hosted === 'AI';
function context(c, sentence) {
  return '<details><summary>Full passage</summary><p class="context">'+esc(c.left)+
    '<mark>'+esc(sentence)+'</mark>'+esc(c.right)+'</p></details>';
}
function panel(c, arm) {
  const r = c.arms[arm];
  const badge = (text, rating='') => '<span class="tag '+rating+'">'+esc(text)+'</span>';
  const tags = r.votes ? badge('Meaning '+r.meaning,r.meaning)+badge(r.preference,r.preference) :
    badge(actions[r.decision] || r.decision);
  const notes = r.votes ? '<details><summary>All three reviews</summary><ol>'+
    r.votes.map(([m,p,reason]) => '<li><b>'+esc(m)+' / '+esc(p)+'</b> '+esc(reason)+'</li>').join('')+
    '</ol></details>' : '';
  const raw = r.raw == null ? '' : '<details><summary>Raw reply</summary><pre>'+esc(r.raw)+'</pre></details>';
  return '<div><h2>'+names[arm]+'</h2>'+tags+'<p class="prose">'+esc(r.after)+'</p>'+
    notes+context(c,r.after)+raw+'</div>';
}
function row(name,s) {
  const hosted = s.hosted && s.hosted !== 'unavailable' ?
    esc(s.hosted)+number(s.fraction)+(s.version ? ' (v'+esc(s.version)+')' : '') :
    '<span class="missing">Unavailable</span>';
  return '<tr><th scope="row">'+name+'</th><td>'+esc(s.smaug)+number(s.marked)+'</td><td>'+
    hosted+'</td><td>'+esc(s.roberta)+number(s.score)+(s.truncated?' (truncated)':'')+'</td></tr>';
}
function article(c) {
  const info = [c.id,c.source,c.generator].filter(Boolean).map(esc).join(' / ');
  return '<article><div class="id"><small>Original / '+info+'</small>'+
    (both(c)?'<small>Smaug and Pangram both labeled the original AI</small>':'')+
    '</div><p class="prose">'+esc(c.before)+'</p>'+context(c,c.before)+
    '<section>'+Object.keys(names).map(a=>panel(c,a)).join('')+'</section>'+
    '<table aria-label="Detector scores"><thead><tr><th>Passage</th><th>Smaug</th>'+
    '<th>Hosted Pangram</th><th>Open RoBERTa</th></tr></thead><tbody>'+row('Original',c.scores)+
    Object.keys(names).map(a=>row(names[a],c.arms[a].scores)).join('')+'</tbody></table></article>';
}
function render() {
  const value = id => byId(id).value;
  const arm = value('arm'), action = value('action'), q = value('query').trim().toLowerCase();
  const pool = cases.filter(c=>c.cohort===value('cohort'));
  const shown = pool.filter(c=>{
    const r = c.arms[arm];
    if (action==='same' && r.decision==='edit') return false;
    if (action==='edit' && r.decision!=='edit') return false;
    if (action==='rejected' && !['invalid','scope'].includes(r.decision)) return false;
    if (['meaning','preference'].some(k=>value(k) && r[k]!==value(k))) return false;
    return !q || [c.id,c.source,c.generator,c.left+c.before+c.right,...Object.values(c.arms).map(a=>a.after)]
      .some(t=>String(t ?? '').toLowerCase().includes(q));
  });
  shown.sort((a,b)=>Number(b.arms[arm].decision==='edit')-Number(a.arms[arm].decision==='edit'));
  const edits = shown.filter(c=>c.arms[arm].decision==='edit').length;
  const count = (n, noun) => n+' '+noun+(n===1?'':'s');
  byId('summary').textContent = shown.length+' of '+count(pool.length,'passage')+' / '+
    count(edits,'edit')+' by '+names[arm]+' / '+count(shown.filter(both).length,'original')+
    ' labeled AI by both Smaug and hosted Pangram';
  byId('results').innerHTML = shown.map(article).join('') || '<p>No matches. Reset the filters to show generated passages.</p>';
}
byId('filters').oninput = render;
byId('filters').onsubmit = event => event.preventDefault();
byId('filters').onreset = () => setTimeout(render,0);
render();
</script>
</html>
"""


if __name__ == "__main__":
    cases = load_cases()
    destination = OUT / "review.html"
    destination.write_text(render(cases), encoding="utf-8")
    print(f"{len(cases)} passages in {destination}")
