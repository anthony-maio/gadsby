"""Build a standalone comparison of the one-, two- and three-sentence edits."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "sentence-multi-1218"

PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Gadsby | One, two or three sentence edits</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f5f2;color:#172d31;font:16px/1.5 system-ui;font-variant-numeric:tabular-nums}
main{margin:auto;width:min(1480px,94%);padding:32px 0}
h1,h2,h3,p{margin:0 0 10px}
h1{font:600 clamp(28px,3vw,40px)/1.2 Georgia,serif}
header{max-width:910px}header p{color:#314d4c}
small,label,summary,button,th{font:600 14px/1.4 system-ui;color:#185952}
small{letter-spacing:.1em}summary,button,select{cursor:pointer}
details p,details ol{margin:8px 0;font-size:15px}ol{padding-left:21px}li+li{margin-top:6px}
#overview,article{border:1px solid #c7d5ce;border-radius:7px;background:white;overflow:hidden}
#overview{margin:22px 0 4px;overflow-x:auto}
table{border-collapse:collapse;width:100%;text-align:right;font-size:15px}
th,td{padding:7px 18px;border-bottom:1px solid #e1e7e3;white-space:nowrap}
thead{background:#e5ede8}tbody tr:last-child>*{border-bottom:0}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th:first-child{background:#e5ede8}
form{position:sticky;top:0;z-index:1;background:#f3f5f2;padding:12px 0 10px}
.controls{display:grid;grid-template-columns:1fr 1fr 1.3fr 1.5fr;gap:12px}
input,select,button{background:white;border:1px solid #93aba2;border-radius:5px}
input,select{width:100%;display:block;color:#172d31;font:15px system-ui;margin-top:5px;padding:9px}
button{padding:4px 12px}button:hover{background:#e5ede8}
.tools,h2,.score,.quality{display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px}
.tools{justify-content:space-between;margin-top:10px;color:#415451;font-size:14px}
#count{font-weight:600;color:#172d31}
article{margin:0 0 24px;overflow-wrap:anywhere}
h2{margin:0;background:#194e49;color:#fff;font-size:16px;padding:10px 18px}
h2 span{font-weight:400;font-size:14px}
.versions{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
section{padding:18px 20px}section+section{border-left:1px solid #d0dcd6}
h3{font-size:18px;margin-bottom:5px}
.score{font-size:14px;color:#364f50}.score b{font-size:16px;color:#172d31}
.sentence{font:19px/1.55 Georgia,serif;white-space:pre-wrap;margin:16px 0}
mark{color:inherit;background:#ffeeb4}mark.edit{background:#cef0e1}
mark[data-mark]::before{content:attr(data-mark);font:700 .72em system-ui;vertical-align:super;padding:0 3px}
.marks{border-top:1px solid #d0dcd6}
.marks td,.marks th{padding:6px 0;font-size:14px}
.quality{margin:12px 0;font-size:14px}
.pass,.neutral,.fail{display:inline-block;border-radius:4px;padding:3px 7px;font-size:14px}
.pass{background:#dcf0e7;color:#10523d}.neutral{background:#ebefef;color:#455753}
.fail{background:#fae8df;color:#893425}
@media(max-width:1100px){
 .versions{grid-template-columns:repeat(2,minmax(0,1fr))}
 section:first-child{grid-column:1/-1;border-bottom:1px solid #d0dcd6}
 section:nth-child(2){border-left:0}
}
@media(max-width:820px){
 form{position:static}.controls{grid-template-columns:repeat(2,minmax(0,1fr))}
 th,td{padding:7px 10px}section{padding:16px}
}
@media(max-width:700px){
 main{padding-top:18px}.versions{display:block}
 section+section{border-left:0}section:last-child{border-top:1px solid #d0dcd6}
}
</style>
<main>
<header>
<small id="study"></small>
<h1>One, two or three sentence edits</h1>
<p>The document score averages Smaug's nonhuman marginal probability across all tokens in
a passage. The verdict is Smaug's label for the whole passage. The score can fall while
the verdict stays the same.</p>
<details>
<summary>How to read the scores and reviews</summary>
<p>The three forced versions always make the specified number of edits. The saved single
edit baseline leaves 12 passages alone. Every mean includes all passages, even the ones
that stayed the same. A sentence is flagged if it overlaps a nonhuman segment.</p>
<p>Screened means every edit cleared both meaning checks and the initial prose screen.
To qualify, a version has to preserve the meaning and read at least as well as the original
in the final review. Its document score also has to fall at least one percentage point.</p>
<p>Acceptable edits passed the final meaning review and read at least as well.
Prose counts show better, tied and worse in that order. We reviewed all forced versions
again as whole passages. The saved baseline keeps its original ratings.</p>
<p>Changes are relative to the original. A negative number in percentage points (pp)
means the score fell. Filters apply to the right version and leave the totals alone.</p>
</details>
</header>
<div id="overview" tabindex="0" role="region" aria-label="All passages">
<table aria-label="Summary across all passages">
<thead><tr><th>Version</th><th>Edited</th><th>Screened</th><th>Meaning passed</th>
<th>Prose + / = / -</th><th>Acceptable</th><th>Qualified</th>
<th>Verdict changed</th><th>Mean document score</th><th>vs. original</th></tr></thead>
<tbody id="totals"></tbody>
</table>
</div>
<form id="settings">
<div class="controls">
<label>Left version<select id="left"></select></label>
<label>Right version<select id="right"></select></label>
<label>Show on right<select id="filter">
<option value="all">All results</option>
<optgroup label="Document verdict vs. original">
<option value="changed">Verdict changed</option><option value="same">Verdict unchanged</option>
</optgroup>
<optgroup label="Selection and outcome">
<option value="screened">Screened</option><option value="miss">Missed screen</option>
<option value="acceptable">Acceptable</option>
<option value="qualified">Qualified</option><option value="unqualified">Did not qualify</option>
<option value="kept">Original retained</option>
</optgroup>
<optgroup label="Final meaning">
<option value="pass">Meaning passed</option><option value="borderline">Meaning borderline</option>
<option value="fail">Meaning failed</option>
</optgroup>
<optgroup label="Final prose">
<option value="better">Better prose</option><option value="tie">Equal prose</option>
<option value="worse">Worse prose</option>
</optgroup>
</select></label>
<label>Search<input type="search" id="query" placeholder="ID, source or wording"></label>
</div>
<div class="tools"><span id="count" role="status"></span>
<span><mark>Original</mark> and <mark class="edit">edited</mark> sentences are numbered in edit order.</span>
<button type="button" id="clear">Clear filters</button></div>
</form>
<div id="results"></div>
</main>
<script>
const cases=__CASES__;
const names={original:"Original",one:"1 edit",two:"2 edits",three:"3 edits",prior:"Saved single edit"};
const acceptable=p=>p.meaning==="pass" && p.preference!=="worse";
const $=id=>document.getElementById(id);
const pct=x=>x.toFixed(3)+"%";
const delta=x=>Math.abs(x)<0.0005?"0.000 pp":(x>0?"+":"")+x.toFixed(3)+" pp";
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
  const edits=cases.filter(c=>c[key].count>0);
  const tr=put($("totals"),"tr");
  put(tr,"th",name);
  put(tr,"td",edits.length+" / "+cases.length);
  const total=fn=>edits.filter(c=>fn(c[key])).length;
  const prose=["better","tie","worse"].map(grade=>total(p=>p.preference===grade)).join(" / ");
  for(const value of [total(p=>p.screened),total(p=>p.meaning==="pass"),prose,
                     total(acceptable),total(p=>p.qualified)])put(tr,"td",original?"--":value);
  put(tr,"td",original?"--":cases.filter(c=>c[key].label!==c.original.label).length);
  const avg=mean(key);
  put(tr,"td",pct(avg));
  put(tr,"td",original?"--":delta(avg-base));
 }
}

function passage(parent,p,original){
 const text=put(parent,"p","","sentence");
 // Python offsets count Unicode code points. Sort a copy and keep each edit's index.
 const chars=Array.from(p.text);
 const spans=p.intervals.map(([a,b],i)=>({a,b,i})).sort((x,y)=>x.a-y.a);
 let start=0;
 for(const {a,b,i} of spans){
  if(!original && i>=p.count)continue;
  text.append(chars.slice(start,a).join(""));
  const mark=put(text,"mark",chars.slice(a,b).join(""),original?"":"edit");
  mark.dataset.mark=i+1;
  start=b;
 }
 text.append(chars.slice(start).join(""));
}

function show(parent,c,key){
 const p=c[key],base=c.original,original=key==="original";
 const panel=put(parent,"section");
 put(panel,"h3",names[key]+(key==="prior"?(p.count?" / 1 edit":" / Original retained"):""));
 const score=put(panel,"div","","score");
 put(score,"b",pct(p.document_pct));
 if(!original)put(score,"span",delta(p.document_pct-base.document_pct));
 put(score,"span","Verdict "+p.label,p.label!==base.label?"neutral":"");
 passage(panel,p,original);
 const table=put(panel,"table","","marks");
 table.setAttribute("aria-label",names[key]+" sentence scores");
 for(const [i,value] of p.scores.entries()){
  const tr=put(table,"tr");
  put(tr,"th",(i+1)+" "+(original?"Marked":i<p.count?"Edited":"Kept"));
  put(tr,"td",pct(value));
  if(!original)put(tr,"td",delta(value-base.scores[i]));
  put(tr,"td",p.flagged[i]?"Flagged":"Clear");
 }
 if(!p.count)return;
 const review=put(panel,"div","","quality");
 put(review,"span","Meaning "+p.meaning,{pass:"pass",fail:"fail"}[p.meaning]||"neutral");
 put(review,"span","Prose "+p.preference,p.preference==="worse"?"fail":"neutral");
 put(review,"span",p.screened?"Screened":"Missed screen");
 put(review,"b",p.qualified?"Qualified":"Did not qualify",p.qualified?"pass":"neutral");
 if(p.reasons.length){
  const detail=put(panel,"details");
  put(detail,"summary","Review notes");
  const list=put(detail,"ol");
  for(const reason of p.reasons)put(list,"li",reason);
 }
}

function matches(c,key,filter){
 const p=c[key];
 switch(filter){
  case "all":return true;
  case "changed":return p.label!==c.original.label;
  case "same":return p.label===c.original.label;
  case "screened":return p.count && p.screened;
  case "miss":return p.count && !p.screened;
  case "acceptable":return acceptable(p);
  case "qualified":return p.qualified;
  case "unqualified":return !p.qualified;
  case "kept":return !p.count;
  default:return p.meaning===filter || p.preference===filter;
 }
}
function render(){
 const left=$("left").value,right=$("right").value,filter=$("filter").value;
 const query=$("query").value.trim().toLowerCase();
 const results=$("results");
 results.replaceChildren();
 for(const c of cases){
  if(!matches(c,right,filter))continue;
  const fields=[c.id,c.source,c.original.text,c[left].text,c[right].text];
  if(query && !fields.some(t=>String(t).toLowerCase().includes(query)))continue;
  const row=put(results,"article");
  put(put(row,"h2",c.id),"span",c.source);
  const panels=put(row,"div","","versions");
  for(const key of ["original",left,right])show(panels,c,key);
 }
 $("count").textContent="Showing "+results.childElementCount+" of "+cases.length+" passages";
 if(!results.childElementCount)put(results,"p","No passages match this search and filter.");
}
summarize();
$("left").value="one";
$("right").value="three";
$("settings").onsubmit=e=>e.preventDefault();
$("settings").oninput=render;
$("clear").onclick=()=>{
 $("query").value="";
 $("filter").value="all";
 render();
};
render();
</script>
</html>
"""


def main():
    with (OUT / "cases.jsonl").open(encoding="utf-8") as stream:
        cases = [json.loads(line) for line in stream if line.strip()]
    if not cases:
        raise ValueError("No passages in cases.jsonl")
    data = json.dumps(cases, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (OUT / "review.html").write_text(PAGE.replace("__CASES__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
