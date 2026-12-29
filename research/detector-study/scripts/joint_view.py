"""Offline reader for the same 55 sentences with paired scores and final reviews."""

import json

from joint_packets import OUT, rows

PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<link rel="icon" href="data:,">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gadsby | Writing quality and Smaug</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f2;color:#172d31;font:16px/1.5 system-ui;margin:0}
main{margin:auto;width:min(1200px,94%);padding:38px 0}h1,h2,p{margin:0 0 12px}h1{font:600 36px Georgia}
h2,small,label{font:600 14px system-ui;color:#185952}header{max-width:880px;margin-bottom:22px}
form,.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
form{position:sticky;top:0;background:#f3f5f2;grid-template-columns:1.1fr 1.1fr 1fr 1fr;padding:12px 0}
input,select{width:100%;background:white;color:#172d31;border:1px solid #96aba6;border-radius:4px;padding:10px 6px;font:15px system-ui;margin-top:6px}
article,section{border:1px solid #cbd6d3;border-radius:6px;background:white;padding:18px 22px;margin-bottom:16px}
section{border-top:3px solid #126959}section b{display:block;font-size:18px}
section div{margin:3px 0;font-size:15px}#count{font-size:14px;font-weight:600;margin:14px 0}
.sentence{font:20px/1.45 Georgia;margin:10px 0 16px}
.panel{border-top:2px solid #84aa9d;padding:12px 0;overflow-wrap:anywhere}
.note{font-size:14px;color:#344e52}.ok,.bad,.neutral{padding:5px 8px;border-radius:4px;background:#e0f1e6;color:#125535;font-weight:600;display:inline-block;margin:0 0 8px;font-size:14px}
.bad{background:#f9e7de;color:#903b2d}.neutral{background:#ebefef;color:#445453}
details{font-size:15px;margin-top:8px}summary{cursor:pointer;color:#185952}
details p{margin-top:10px}mark{background:#ffedac}
@media(max-width:880px){form{position:static;grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}section{margin:0}article{padding:14px}h1{font-size:31px}}
</style>
<main>
<header><small>GADSBY / 55 PASSAGES</small><h1>Writing quality and Smaug</h1>
<p>Each edit changes just the marked sentence. An acceptable edit preserves the meaning and reads at least as well as the original. The two score cutoffs show how large a drop survives that test. A document verdict covers the whole passage.</p>
<details><summary>How we chose the edits</summary><p>The pilot generated 16 distinct rewrites. Two reviewers checked meaning. The prose screen added a third check before ranking. Within 0.10 point of the lowest score, we preferred stronger prose and then the earlier draw. The exact minimum skips this tie rule. The three reference edits came from separate editors. None entered the pilot pool.</p><p>Three separate model reviews rated meaning and prose against the original. The cards show the middle ratings. The averages cover all 55, retaining the original score where no edit passed. Display filters apply to the right column and leave the totals alone.</p></details></header>
<form id="settings">
<label>Compare<select id="left"></select></label>
<label>With<select id="right"></select></label>
<label>Show on right<select id="filter">
<option value="all">All results</option><option value="good">Acceptable</option>
<option value="small">Acceptable / 0.10+ drop</option><option value="big">Acceptable / 1+ drop</option>
<option value="verdict">Verdict changed</option><option value="miss">No selection</option>
<option value="decline">Worse prose</option><option value="gain">New 1+ point win</option><option value="loss">Lost 1+ point win</option></select></label>
<label>Search<input id="query" type="search" placeholder="ID, source or wording"></label>
</form>
<div id="totals" class="two"></div><div id="count" role="status"></div><div id="results"></div>
</main>
<script>
const data=__CASES__;
const names={first:"Saved first choice",live:"Colab first choice",earliest:"First meaning pass",best8:"Meaning / lowest of 8",best:"Meaning / lowest of 16",prose8:"Prose screen / 8",prose16:"Prose screen / 16",minimum:"Prose / exact minimum",natural:"Reference / natural",recast:"Reference / recast",voice:"Reference / rhythm"};
const $=k=>document.getElementById(k);
function put(parent,tag,text='',cls=''){
 const node=document.createElement(tag);node.textContent=text;node.className=cls;
 parent.append(node);return node;
}
for(const id of ['left','right'])for(const [key,label] of Object.entries(names))$(id).add(new Option(label,key));
$('left').value='first';$('right').value='prose16';
const good=p=>!!p&&p.meaning==='pass'&&p.preference!=='worse';
const big=p=>good(p)&&p.drop_pp>=1;
const signed=x=>(x>0?'+':'')+x.toFixed(3)+' pp';
function totals(key){
 const panel=put($('totals'),'section'),picks=data.map(c=>c[key]).filter(Boolean);
 const avg=data.reduce((sum,c)=>sum+(c[key]?.pct??c.original_pct),0)/data.length;
 put(panel,'b',names[key]);
 put(panel,'div',picks.length+' edits / '+picks.filter(good).length+' acceptable / '+picks.filter(p=>p.qualified).length+' with 0.10+ drop / '+picks.filter(big).length+' with 1+ drop');
 put(panel,'div',avg.toFixed(3)+'% mean / '+picks.filter(p=>p.label!=='AI').length+' verdict changes','note');
}
function show(c,key,host){
 const p=c[key],col=put(host,'div','','panel');put(col,'h2',names[key]);
 if(!p){put(col,'p','No eligible edit. Original retained.','sentence');return;}
 put(col,'p',p.after,'sentence');
 put(col,'div','Meaning '+p.meaning+' / Prose '+p.preference,good(p)?'ok':p.preference==='worse'||p.meaning==='fail'?'bad':'neutral');
 put(col,'div',p.pct.toFixed(3)+'% / '+signed(-p.drop_pp)+' vs. original / '+p.label,'note');
 const d=put(col,'details');put(d,'summary','Review notes and context');
 const ul=put(d,'ul');for(const note of p.reasons)put(ul,'li',note);
 const t=put(d,'p',c.left);put(t,'mark',p.after);t.append(c.right);
}
function render(){
 const l=$('left').value,r=$('right').value,q=$('query').value.toLowerCase().trim(),filter=$('filter').value;
 $('totals').replaceChildren();totals(l);totals(r);
 const list=$('results');list.replaceChildren();
 for(const c of data){
  const p=c[r],a=c[l],match={all:true,good:good(p),small:p?.qualified,big:big(p),verdict:p&&p.label!==c.original_label,miss:!p,decline:p?.preference==='worse',gain:big(p)&&!big(a),loss:big(a)&&!big(p)};
  if(!match[filter]||![c.id,c.source,c.left,c.before,c.right,a?.after,p?.after].some(t=>t?.toLowerCase().includes(q)))continue;
  const row=put(list,'article');
  put(row,'h2',c.id+' / '+c.source+' / Original '+c.original_pct.toFixed(3)+'% / '+c.original_label);
  put(row,'p',c.before,'sentence');const panels=put(row,'div','','two');show(c,l,panels);show(c,r,panels);
 }
 $('count').textContent='Showing '+list.childElementCount+' of '+data.length+' passages';
}
$('settings').onsubmit=e=>e.preventDefault();$('settings').oninput=render;render();
</script></html>"""


def main():
    values = rows(OUT / "cases.jsonl")
    encoded = json.dumps(values, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (OUT / "review.html").write_text(PAGE.replace("__CASES__", encoded), encoding="utf-8")


if __name__ == "__main__":
    main()
