"""Build a self-contained reader for adaptive and fixed sentence edits."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "sentence-adaptive-1218"

PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Gadsby | Adaptive and fixed sentence edits</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f5f2;color:#172d31;font:16px/1.5 system-ui;font-variant-numeric:tabular-nums}
main{margin:auto;width:min(1480px,94%);padding:32px 0}
h1,h2,h3,h4,p{margin:0 0 10px}
h1{font:600 clamp(28px,3vw,42px)/1.2 Georgia,serif;margin-top:6px}
header{max-width:900px}header p{color:#314d4c}
small,label,summary,button,th{font:600 14px/1.4 system-ui;color:#185952}
small{letter-spacing:.1em}summary,button,select{cursor:pointer}
details p,details ol{margin:8px 0;font-size:15px}ol{padding-left:21px}li+li{margin-top:6px}
#overview,article{border:1px solid #c7d5ce;border-radius:8px;background:white;overflow:hidden}
#overview{margin:20px 0 12px;overflow-x:auto}
table{border-collapse:collapse;width:100%;text-align:right;font-size:15px}
th,td{padding:8px 14px;border-bottom:1px solid #e1e7e3;white-space:nowrap}
thead{background:#e5ede8}tbody tr:last-child>*{border-bottom:0}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th:first-child{background:#e5ede8}
#totals tr:last-child>*{background:#ecf7ef;font-weight:600}
#breakdown{display:flex;flex-wrap:wrap;gap:5px 16px;margin-bottom:14px;font-size:14px;color:#36554e}
form{position:sticky;top:0;z-index:1;background:#f3f5f2;padding:12px 0}
.controls{display:grid;grid-template-columns:1fr 1fr 1fr 1.3fr 1.35fr;gap:12px}
input,select,button{background:white;border:1px solid #93aba2;border-radius:5px}
input,select{width:100%;display:block;color:#172d31;font:15px system-ui;margin-top:5px;padding:9px}
button{padding:5px 12px}button:hover{background:#e5ede8}
:focus-visible{outline:3px solid #088477;outline-offset:1px}
.tools,h2,.score,.quality,.decision{display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px}
.tools{justify-content:space-between;margin-top:10px;color:#415451;font-size:14px}
#count{font-weight:600;color:#172d31}
article{margin:0 0 24px;overflow-wrap:anywhere}
h2{margin:0;background:#194e49;color:#fff;font-size:16px;padding:10px 18px}
h2 span{font-weight:400;font-size:14px}
.versions,.steps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
section{padding:18px 20px}section+section{border-left:1px solid #d0dcd6}
h3{font-size:18px;margin-bottom:5px}
.score{font-size:14px;color:#364f50}.score b{font-size:16px;color:#172d31}
.sentence{font:19px/1.55 Georgia,serif;white-space:pre-wrap;margin:16px 0}
mark{color:inherit;background:#ffeeb4}mark.edit{background:#cef0e1}
mark[data-mark]::before{content:attr(data-mark);font:700 .72em system-ui;vertical-align:super;padding:0 3px}
.marks{border-top:1px solid #d0dcd6}
.marks td,.marks th{padding:6px 0;font-size:14px}
.quality{margin-top:14px;font-size:14px;gap:6px}section details{margin-top:10px}
.pass,.neutral,.fail{display:inline-block;border-radius:4px;padding:3px 7px;font-size:14px}
.pass{background:#dcf0e7;color:#10523d}.neutral{background:#ebefef;color:#455753}
.fail{background:#fae8df;color:#893425}
.trail{padding:15px 20px;background:#f8faf9;border-top:1px solid #d0dcd6}
.trail h3{font-size:15px;margin-bottom:10px}
.steps{gap:12px}.step{border-left:3px solid #b6c7c2;padding-left:12px;font-size:14px}
.step.accepted{border-left-color:#238361}
.step p{margin:4px 0 0}.muted{color:#425856;font-size:14px}
@media(max-width:1100px){
 .versions{grid-template-columns:repeat(2,minmax(0,1fr))}
 section:first-child{grid-column:1/-1;border-bottom:1px solid #d0dcd6}
 section:nth-child(2){border-left:0}
 form{position:static}.controls{grid-template-columns:repeat(4,minmax(0,1fr))}
 .controls label:last-child{grid-column:1/-1}
}
@media(max-width:820px){
 .controls{grid-template-columns:repeat(2,minmax(0,1fr))}
 th,td{padding:7px 10px}section,.trail{padding:16px}
 .steps{grid-template-columns:1fr}.tools span:nth-child(2){order:3;width:100%}
}
@media(max-width:700px){
 main{padding-top:18px}.versions{display:block}
 section+section{border-left:0}section:last-child{border-top:1px solid #d0dcd6}
}
</style>
<main>
<header>
<small id="study"></small>
<h1>When was another edit worth keeping?</h1>
<p>The adaptive run could change any of the three marked sentences or leave the passage alone.
Each decision used the passage with the edits already accepted. Compare it with the runs
that always changed one, two or three sentences. Adaptive accepts any decrease if
both reviewers approve the edit. The 0.10 pp version requires at least a tenth of
a percentage point per step.</p>
<details>
<summary>How to read the scores and reviews</summary>
<p>Smaug's document score averages its nonhuman probability across all tokens in the passage.
The verdict is a separate label. Small score changes can disappear when rounded.
Differences are in percentage points (pp). Negative means the score fell.</p>
<p>Acceptable edits preserved the meaning and read at least as well as the original in the final review.
To qualify, an acceptable edit also had to lower the document score by at least one point.
Only edited passages count toward those outcomes. Every mean includes all passages.</p>
<p>Sentence numbers follow the order in which we considered edits. A sentence is flagged if it
overlaps a nonhuman segment. Each adaptive step shows how many eligible rewrites lowered the
current document score. The step scores show what changed after the decision.</p>
</details>
</header>
<div id="overview" tabindex="0" role="region" aria-label="Summary for all passages">
<table aria-label="Full comparison">
<thead><tr><th>Version</th><th>Edited</th><th>Meaning passed</th>
<th>Better / Tie / Worse</th><th>Acceptable</th><th>Qualified</th>
<th>AI / Mixed / Human</th><th>Mean score</th><th>vs. original</th></tr></thead>
<tbody id="totals"></tbody>
</table>
</div>
<div id="breakdown"></div>
<form id="settings">
<div class="controls">
<label>Left version<select id="left"></select></label>
<label>Right version<select id="right"></select></label>
<label>Edits on right<select id="edits"><option value="">Any count</option>
<option value="0">Unchanged</option><option value="1">1 edit</option>
<option value="2">2 edits</option><option value="3">3 edits</option></select></label>
<label>Outcome on right<select id="filter">
<option value="all">All results</option>
<optgroup label="Verdict vs. original">
<option value="changed">Verdict changed</option><option value="same">Verdict unchanged</option>
<option value="good-change">Changed and acceptable</option>
</optgroup>
<optgroup label="Final review">
<option value="acceptable">Acceptable</option>
<option value="qualified">Qualified</option><option value="unqualified">Did not qualify</option>
<option value="pass">Meaning passed</option><option value="borderline">Meaning borderline</option>
<option value="fail">Meaning failed</option>
<option value="better">Better prose</option><option value="tie">Equal prose</option>
<option value="worse">Worse prose</option>
</optgroup>
</select></label>
<label>Search<input type="search" id="query" placeholder="ID, source or wording"></label>
</div>
<div class="tools"><span id="count" role="status"></span>
<span><mark>Original marks</mark> and <mark class="edit">accepted changes</mark> in each passage.
Filters leave the totals above unchanged.</span>
<button type="button" id="clear">Clear filters</button></div>
</form>
<div id="results"></div>
</main>
<script>
const cases=__CASES__;
const names={original:"Original",one:"Fixed 1",two:"Fixed 2",three:"Fixed 3",adaptive:"Adaptive",tenth:"Adaptive / 0.10 pp"};
const acceptable=p=>p.count>0 && p.meaning==="pass" && ["better","tie"].includes(p.preference);
const $=id=>document.getElementById(id);
const pct=x=>x.toFixed(3)+"%";
function delta(x){
 const s=Math.abs(x);
 const value=s && s<0.001?x.toPrecision(2):x.toFixed(3);
 return (x>0?"+":"")+value+" pp";
}
function put(parent,tag,text="",cls=""){
 const node=document.createElement(tag);
 node.textContent=text;
 node.className=cls;
 parent.append(node);
 return node;
}

function summarize(){
 $("study").textContent="GADSBY / SMAUG / "+cases.length+" PASSAGES";
 const mean=key=>cases.reduce((sum,c)=>sum+c[key].document_pct,0)/cases.length;
 const base=mean("original");
 for(const [key,name] of Object.entries(names)){
  const original=key==="original";
  if(!original)for(const id of ["left","right"])$(id).add(new Option(name,key));
  const all=cases.map(c=>c[key]),edits=all.filter(p=>p.count>0);
  const tr=put($("totals"),"tr");
  put(tr,"th",name);
  put(tr,"td",edits.length+" / "+cases.length);
  const total=fn=>edits.filter(fn).length;
  const prose=["better","tie","worse"].map(grade=>total(p=>p.preference===grade)).join(" / ");
  for(const value of [total(p=>p.meaning==="pass"),prose,total(acceptable),total(p=>p.qualified)]){
   put(tr,"td",original?"--":value);
  }
  put(tr,"td",["AI","Mixed","Human"].map(label=>all.filter(p=>p.label===label).length).join(" / "));
  const avg=mean(key);
  put(tr,"td",pct(avg));
  put(tr,"td",original?"--":delta(avg-base));
 }
 put($("breakdown"),"b","Adaptive decisions");
 for(const [n,title] of ["unchanged","with 1 edit","with 2 edits","with 3 edits"].entries()){
  put($("breakdown"),"span",cases.filter(c=>c.adaptive.count===n).length+" "+title);
 }
}

function passage(parent,p,original){
 const text=put(parent,"p","","sentence");
 // Python offsets are code points. Display each slot at its position in the document.
 const chars=Array.from(p.text);
 const spans=p.intervals.map(([a,b],i)=>({a,b,slot:i+1})).sort((x,y)=>x.a-y.a);
 let start=0;
 for(const {a,b,slot} of spans){
  if(!original && !p.changed_slots.includes(slot))continue;
  text.append(chars.slice(start,a).join(""));
  const mark=put(text,"mark",chars.slice(a,b).join(""),original?"":"edit");
  mark.dataset.mark=slot;
  start=b;
 }
 text.append(chars.slice(start).join(""));
}

function show(parent,c,key){
 const p=c[key],base=c.original,original=key==="original";
 const panel=put(parent,"section");
 const count=p.count?p.count+(p.count===1?" edit":" edits"):"unchanged";
 put(panel,"h3",names[key]+(p.steps?" / "+count:""));
 const score=put(panel,"div","","score");
 put(score,"b",pct(p.document_pct));
 if(!original)put(score,"span",delta(p.document_pct-base.document_pct));
 put(score,"span","Verdict "+p.label,p.label!==base.label?"neutral":"");
 passage(panel,p,original);
 const table=put(panel,"table","","marks");
 table.setAttribute("aria-label",names[key]+" sentence scores");
 for(const [i,value] of p.scores.entries()){
  const tr=put(table,"tr");
  const state=original?"Marked":p.changed_slots.includes(i+1)?"Edited":"Kept";
  put(tr,"th",(i+1)+" "+state);
  put(tr,"td",pct(value));
  if(!original)put(tr,"td",delta(value-base.scores[i]));
  put(tr,"td",p.flagged[i]?"Flagged":"Clear");
 }
 if(original)return;
 if(!p.count){
  put(panel,"div","Original retained. No edit to review.","quality muted");
  return;
 }
 const review=put(panel,"div","","quality");
 put(review,"span","Meaning "+p.meaning,{pass:"pass",fail:"fail"}[p.meaning]||"neutral");
 put(review,"span","Prose "+p.preference,{better:"pass",worse:"fail"}[p.preference]||"neutral");
 put(review,"b",p.qualified?"Qualified":"Did not qualify",p.qualified?"pass":"neutral");
 if(p.reasons.length){
  const detail=put(panel,"details");
  put(detail,"summary","Final review notes");
  const list=put(detail,"ol");
  for(const reason of p.reasons)put(list,"li",reason);
 }
}

function decisions(parent,adaptive,key){
 const trail=put(parent,"div","","trail");
 put(trail,"h3",names[key]+" decisions");
 const list=put(trail,"div","","steps");
 for(const s of adaptive.steps){
  const item=put(list,"div","",s.accepted?"step accepted":"step");
  const head=put(item,"div","","decision");
  put(head,"b","Mark "+s.slot);
  put(head,"span",s.accepted?"Accepted":"Skipped",s.accepted?"pass":"neutral");
  put(item,"p",s.reason);
  put(item,"p",s.eligible+" eligible / "+s.lower+" met score rule / "+s.passed+" passed review","muted");
  put(item,"p",pct(s.before_pct)+" to "+pct(s.after_pct)+" ("+delta(s.after_pct-s.before_pct)+")","muted");
 }
}

function matches(c,key,filter){
 const p=c[key],changed=p.label!==c.original.label;
 switch(filter){
  case "all":return true;
  case "changed":return changed;
  case "same":return !changed;
  case "good-change":return changed && acceptable(p);
  case "acceptable":return acceptable(p);
  case "qualified":return p.qualified;
  case "unqualified":return !p.qualified;
  default:return p.meaning===filter || p.preference===filter;
 }
}
function render(){
 const left=$("left").value,right=$("right").value,filter=$("filter").value;
 const edits=$("edits").value,query=$("query").value.trim().toLowerCase();
 const results=$("results");
 results.replaceChildren();
 for(const c of cases){
  if(edits!=="" && c[right].count!==Number(edits))continue;
  if(!matches(c,right,filter))continue;
  const fields=[c.id,c.source,c.original.text,c[left].text,c[right].text];
  if(query && !fields.some(t=>String(t).toLowerCase().includes(query)))continue;
  const row=put(results,"article");
  put(put(row,"h2",c.id),"span",c.source);
  const panels=put(row,"div","","versions");
  for(const key of ["original",left,right])show(panels,c,key);
  for(const key of new Set([left,right]))if(c[key].steps)decisions(row,c[key],key);
 }
 $("count").textContent="Showing "+results.childElementCount+" of "+cases.length+" passages";
 if(!results.childElementCount)put(results,"p","No passages match this search and filter.");
}
summarize();
$("left").value="one";
$("right").value="adaptive";
$("settings").onsubmit=e=>e.preventDefault();
$("settings").oninput=render;
$("clear").onclick=()=>{
 $("query").value="";
 $("edits").value="";
 $("filter").value="all";
 render();
};
render();
</script>
</html>
"""


def render(cases):
    if not cases:
        raise ValueError("No passages in cases.jsonl")
    data = json.dumps(cases, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("__CASES__", data)


def main():
    with (OUT / "cases.jsonl").open(encoding="utf-8") as stream:
        cases = [json.loads(line) for line in stream if line.strip()]
    (OUT / "review.html").write_text(render(cases), encoding="utf-8")


if __name__ == "__main__":
    main()
