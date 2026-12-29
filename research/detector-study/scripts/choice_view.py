"""Build the offline first choice vs. best of 16 sentence review."""

import json
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "sentence-choice-1218"


def comparisons(c):
    """Filter values are relative to the original unless both picks are named."""
    first, best = c["first"], c["best"]
    tags = []
    for pick, prefix in [(first, "first-"), (best, "")]:
        if pick is None:
            continue
        tags.extend([prefix + pick["meaning"], prefix + pick["preference"]])
        if pick["qualified"]:
            tags.append(prefix + "qualified")
        if pick["pct"] < c["original_pct"]:
            tags.append(prefix + "lower")
        if pick["label"] != c["original_label"]:
            tags.append(prefix + "changed")
    if best is None:
        tags.append("none")
    else:
        if best["label"] != first["label"]:
            tags.append("vs-first")
        if best["pct"] != first["pct"]:
            tags.append("below-first" if best["pct"] < first["pct"] else "above-first")
    if ("qualified" in tags) != first["qualified"]:
        tags.append("lost" if first["qualified"] else "gained")
    return tags


def totals(groups):
    def row(title, first, best):
        return f'<tr><th scope="row">{title}</th><td>{first}</td><td>{best}</td></tr>'

    n = len(groups)
    rows = row("Rewrites to review", n, sum("none" not in tags for tags in groups))
    for label, tag in [
        ("Lower sentence score", "lower"),
        ("Changed document verdict", "changed"),
        ("Meaning preserved", "pass"),
        ("Better prose", "better"),
        ("Worse prose", "worse"),
        ("Qualified", "qualified"),
    ]:
        rows += row(label, sum("first-" + tag in t for t in groups), sum(tag in t for t in groups))
    return f"""<table>
<thead><tr><th scope="col">All {n} passages</th>
<th scope="col">First</th><th scope="col">Best of 16</th></tr></thead>
<tbody>{rows}</tbody></table>"""


def score(pct, label):
    return f"Marked score <b>{pct:.6g}%</b> / Document <b>{escape(label)}</b>"


def delta(points):
    return f"{points:+.5g} pp" if points else "0 pp"


def panel(c, key):
    pick = c[key]
    if pick is None:
        return """<section><h3>Best of 16</h3>
<p class="sentence">No candidate</p>
<p>No rewrite passed both meaning reviews. There was no fallback.</p></section>"""
    first = key == "first"
    title = "First choice" if first else "Best of 16"
    draw = "Archived" if not pick["draw"] else f"Draw {pick['draw']}"
    badges = ""
    for name, field in [("Meaning", "meaning"), ("Prose", "preference")]:
        value = escape(pick[field])
        badges += f'<span class="tag {value}">{name} {value}</span>'
    if pick["qualified"]:
        badges += '<span class="tag qualified">Qualified</span>'
    change = delta(pick["pct"] - c["original_pct"]) + " vs. original"
    if not first:
        change += " / " + delta(pick["pct"] - c["first"]["pct"]) + " vs. first"
    if pick["label"] != c["original_label"]:
        change += " / Verdict changed"
    return f"""<section>
<h3>{title} <span>{escape(draw)}</span></h3>
<div>{badges}</div>
<p class="sentence">{escape(pick["after"])}</p>
<div class="score">{score(pick["pct"], pick["label"])}<br>{change}</div>
</section>"""


def article(c, tags):
    left, right, before = (escape(c[k]) for k in ("left", "right", "before"))

    def context(text):
        return f'<p class="context">{left}<mark>{text}</mark>{right}</p>'

    notes, passages = [], []
    for title, pick in [("First choice", c["first"]), ("Best of 16", c["best"])]:
        if pick is None:
            continue
        reasons = "".join(f"<li>{escape(reason)}</li>" for reason in pick["reasons"])
        notes.append(f"<section><h3>{title}</h3><ol>{reasons}</ol></section>")
        passages.append(f"<section><h3>{title}</h3>{context(escape(pick['after']))}</section>")

    heading = " / ".join(escape(str(x)) for x in [c["id"], c["source"]] if x is not None)
    valid = int(c["valid"])
    noun = "rewrite" if valid == 1 else "rewrites"
    return f"""<article data-tags="{escape(" ".join(tags))}">
<div class="heading"><h2>{heading}</h2>
<span>{valid} distinct valid {noun} / {int(c["passed"])} passed both meaning reviews</span></div>
<h3>Original</h3>
<p class="sentence">{before}</p>
<div class="score">{score(c["original_pct"], c["original_label"])}</div>
<div class="pair">{panel(c, "first")}{panel(c, "best")}</div>
<details><summary>Final review notes</summary><div class="pair">{"".join(notes)}</div></details>
<details><summary>Read in context</summary><h3>Original</h3>{context(before)}
<div class="pair">{"".join(passages)}</div></details>
</article>"""


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Gadsby | First choice vs. best of 16</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f6f5ef;color:#192e32;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1360px;margin:auto;padding:30px 4vw 80px}
header{border-top:5px solid #165c53;padding-top:20px;display:grid;grid-template-columns:1.65fr 1fr;gap:4%;align-items:start}
h1{font:normal clamp(36px,4vw,53px)/1.1 Georgia,serif;letter-spacing:-.02em;margin:10px 0 14px}
p{margin:.5em 0 .8em}
small,h3,thead{font:700 12px/1.5 system-ui;letter-spacing:.07em;text-transform:uppercase;color:#405e61}
h3{margin:10px 0 4px}
h3 span{font-weight:500;margin-left:8px}
details{font-size:14px;color:#354f51;margin:10px 0 0}
summary{cursor:pointer;color:#165c53;font-weight:650}
summary:hover{text-decoration:underline}
table{width:100%;background:white;border-collapse:collapse;font-size:14px;text-align:right}
th,td{border-bottom:1px solid #d2dbd6;padding:9px 12px}
th:first-child{text-align:left}
tbody th{font-weight:500}
td{font-weight:650}
th:last-child,td:last-child{background:#e4f1eb;color:#165c53}
tbody tr:last-child>*{font-weight:700;border-top:2px solid #96b5ac}
form{display:grid;grid-template-columns:repeat(5,minmax(0,1fr)) 1.3fr auto;gap:10px;align-items:end;
 position:sticky;top:0;background:#f6f5effa;padding:18px 0 12px;border-bottom:1px solid #cad6d1}
label{display:grid;gap:4px;min-width:0;font:650 13px system-ui;color:#334c4e}
input,select,button{min-width:0;width:100%;height:40px;padding:6px;font:14px system-ui;color:#192e32;background:white;
 border:1px solid #819994;border-radius:4px}
select:has(option:checked:not([value=""])){background:#e4f1eb;border-color:#165c53}
button{background:#165c53;color:white;cursor:pointer;padding-inline:14px}
button:hover{background:#0e433d}
:focus-visible{outline:3px solid #a65609;outline-offset:2px}
#count{font-weight:650;color:#165c53;font-size:14px;margin:12px 0}
article{background:white;border:1px solid #d2dbd6;border-radius:8px;padding:22px;margin-bottom:18px;overflow-wrap:anywhere}
.heading{display:flex;align-items:baseline;justify-content:space-between;gap:6px;flex-wrap:wrap;color:#165c53}
h2,.heading span{margin:0;font:650 14px/1.45 system-ui}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;margin:16px 0}
section{border-top:2px solid #98b9b4;display:flex;flex-direction:column}
section:nth-child(2){border-color:#165c53}
.sentence,.context{font:21px/1.48 Georgia,serif;white-space:pre-wrap}
.context{font-size:17px}
mark{background:#ffedac;color:#192e32}
.score{margin-top:auto;background:#f1f5f3;color:#365457;padding:9px 12px;font-size:14px}
.score b{color:#192e32}
.tag{display:inline-block;margin:3px 5px 0 0;border-radius:4px;padding:3px 7px;font-size:13px;color:#334c4e;background:#edf2ef}
.pass,.better{background:#dff3e8;color:#17543b}
.fail,.worse{background:#fce5df;color:#8b2916}
.borderline{background:#fff1d4;color:#6a4711}
.qualified{background:#165c53;color:white;font-weight:650}
ol{padding-left:20px;margin:0}li{margin:8px 0;white-space:pre-wrap}
@media(max-width:1180px){
 form{position:static;grid-template-columns:repeat(4,minmax(0,1fr))}.search{grid-column:span 2}
 header{grid-template-columns:1.3fr 1fr}
}
@media(max-width:820px){
 header,.pair{grid-template-columns:1fr;gap:14px}
 main{padding:16px 3vw 60px}article{padding:14px}
 form{grid-template-columns:repeat(2,minmax(0,1fr))}.search{grid-column:span 1}
 button{grid-column:span 2}.sentence{font-size:19px}th,td{padding:7px}
}
</style>
<main>
<header>
<div><small>Gadsby / Frozen pilot / Sentence review</small>
<h1>First choice vs. best of 16</h1>
<p>The first choice is the first valid rewrite we saved from the pilot. For best of 16,
we drew until we had 16 distinct valid rewrites per sentence. Each got two blind model
reviews for meaning. Among the rewrites that passed both, we picked the one with the
lowest Smaug score on the marked sentence. Ties went to the earliest draw.</p>
<p>A separate final review rated meaning and prose against the original. A rewrite
<b>qualified</b> if it passed on meaning, read at least as well and scored at least
0.10 percentage point below the original.</p>
<details><summary>How to read the scores and counts</summary>
<p>Smaug gives the whole document a verdict and the marked sentence a score.
The score can fall without changing the verdict. Differences are in percentage points (pp).
The counts cover every passage. Filters and counts compare each rewrite with the original
unless they name both choices. If nothing passed the filter, the best column has no rewrite
to rate or score.</p></details></div>
__TOTALS__
</header>
<form id="filters" role="search" aria-label="Filter passages">
<label>Outcome<select id="outcome"><option value="">All outcomes</option>
<option value="qualified">Best qualified</option><option value="first-qualified">First qualified</option>
<option value="gained">Only best qualified</option><option value="lost">Only first qualified</option>
<option value="none">No candidate</option></select></label>
<label>Marked score<select id="score"><option value="">All scores</option>
<option value="lower">Best lower</option><option value="first-lower">First lower</option>
<option value="below-first">Best below first</option><option value="above-first">Best above first</option></select></label>
<label>Document verdict<select id="verdict"><option value="">All verdicts</option>
<option value="changed">Best changed</option><option value="first-changed">First changed</option>
<option value="vs-first">Best differs from first</option></select></label>
<label>Final meaning<select id="meaning"><option value="">All ratings</option>
<option value="pass">Best / pass</option><option value="borderline">Best / borderline</option><option value="fail">Best / fail</option>
<option value="first-pass">First / pass</option><option value="first-borderline">First / borderline</option><option value="first-fail">First / fail</option></select></label>
<label>Final prose<select id="preference"><option value="">All ratings</option>
<option value="better">Best / better</option><option value="tie">Best / tie</option><option value="worse">Best / worse</option>
<option value="first-better">First / better</option><option value="first-tie">First / tie</option><option value="first-worse">First / worse</option></select></label>
<label class="search">Find text, source or ID<input type="search" id="query" placeholder="Search passages"></label>
<button type="reset">Reset</button>
</form>
<div id="count" role="status"></div>
<div id="results">__ARTICLES__</div>
<p id="empty" hidden>No passages match. Reset the filters to see all passages.</p>
</main>
<script>
const form = document.getElementById('filters');
const filters = Array.from(form.querySelectorAll('select'));
const query = document.getElementById('query');
const cases = Array.from(document.querySelectorAll('article'), article => ({
  article,
  tags: article.dataset.tags.split(' '),
  text: Array.from(article.querySelectorAll('h2,.context,li'), el => el.textContent.toLowerCase())
}));
function render() {
  const search = query.value.trim().toLowerCase();
  const active = filters.map(filter => filter.value).filter(Boolean);
  let shown = 0;
  for (const {article, tags, text} of cases) {
    article.hidden = !active.every(tag => tags.includes(tag)) ||
      (search !== '' && !text.some(t => t.includes(search)));
    if (!article.hidden) shown++;
  }
  document.getElementById('count').textContent = 'Showing '+shown+' of '+cases.length+' passages';
  document.getElementById('empty').hidden = shown > 0;
}
form.oninput = render;
form.onsubmit = event => event.preventDefault();
form.onreset = () => setTimeout(render, 0);
render();
</script>
</html>
"""


def render(cases):
    groups = [comparisons(c) for c in cases]
    articles = "\n".join(article(c, tags) for c, tags in zip(cases, groups))
    return PAGE.replace("__TOTALS__", totals(groups)).replace("__ARTICLES__", articles)


if __name__ == "__main__":
    with (OUT / "cases.jsonl").open(encoding="utf-8-sig") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    destination = OUT / "review.html"
    destination.write_text(render(cases), encoding="utf-8")
    print(destination)
