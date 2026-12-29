"""Build blinded section A/B pairs (`--prep-blind`) and final Substack Taste-Lock Showcase + Leaderboard Viewer (`--build-report`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

from substack_showcase_prep import lint_md_detailed, verify_markdown_section

CORPUS_DIR = ROOT / "runs/substack-corpus-1227"
OUT_DIR = STUDY / "results/substack-pilot-1227"
BLIND_PATH = Path(r"C:\Users\Ant\.gemini\antigravity\brain\3d4b812f-2d4f-4d3d-af38-a717966d055d\scratch\blind_substack_1227.jsonl")
KEY_PATH = CORPUS_DIR / "blind_substack_key.json"
VERDICTS_PATH = CORPUS_DIR / "blind_substack_verdicts.jsonl"

REWRITE_FILES = (
    CORPUS_DIR / "rewrite_re_read.json",
    CORPUS_DIR / "rewrite_map_territory.json",
)


def digest(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def word_edit_pct(a: str, b: str) -> float:
    wa, wb = a.split(), b.split()
    if not wa:
        return 0.0
    prev = list(range(len(wb) + 1))
    for i, x in enumerate(wa, 1):
        curr = [i] + [0] * len(wb)
        for j, y in enumerate(wb, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if x == y else 1))
        prev = curr
    return round(100.0 * prev[-1] / len(wa), 1)


def prep_blind():
    items = []
    for rf in REWRITE_FILES:
        doc = json.loads(rf.read_text(encoding="utf-8"))
        slug = doc["slug"]
        for sec in doc["sections"]:
            orig = sec["orig_markdown"].strip()
            if "*Anthony Maio is" in orig and len(orig.split()) < 110:
                continue
            for mode in ("aggressive", "surgical"):
                cand = sec[mode].strip()
                items.append((slug, sec["section_idx"], mode, orig, cand))

    rng = random.Random(2026122709)
    rng.shuffle(items)
    blind_rows = []
    key_map = {}
    for idx, (slug, sidx, mode, orig, cand) in enumerate(items, 1):
        pid = f"spair_{idx:02d}"
        flip = rng.random() < 0.5
        pa, pb = (cand, orig) if flip else (orig, cand)
        blind_rows.append(
            {
                "pair_id": pid,
                "genre": "Technical Engineering Essay (Markdown Section)",
                "passage_a": pa,
                "passage_b": pb,
            }
        )
        key_map[pid] = {
            "slug": slug,
            "section_idx": sidx,
            "mode": mode,
            "orig_side": "B" if flip else "A",
            "cand_side": "A" if flip else "B",
        }

    BLIND_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BLIND_PATH.open("w", encoding="utf-8") as f:
        for r in blind_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    KEY_PATH.write_text(json.dumps(key_map, indent=2), encoding="utf-8")
    print(f"Prepared {len(blind_rows)} blinded Substack section pairs -> {BLIND_PATH}")


def unblind(v: dict, ke: dict) -> dict:
    cs = ke["cand_side"]
    pref = v.get("preference", "")
    reg = v.get("register_check", "")
    if cs == "A":
        dumbed = reg in ("A_dumbed_down", "both_elementary")
        if pref in ("strongly_prefer_A", "slightly_prefer_A"):
            rel, st = "prefer_rewrite", ("strong" if "strongly" in pref else "slight")
        elif pref in ("strongly_prefer_B", "slightly_prefer_B"):
            rel, st = "prefer_original", ("strong" if "strongly" in pref else "slight")
        else:
            rel, st = pref, "tie"
    else:
        dumbed = reg in ("B_dumbed_down", "both_elementary")
        if pref in ("strongly_prefer_B", "slightly_prefer_B"):
            rel, st = "prefer_rewrite", ("strong" if "strongly" in pref else "slight")
        elif pref in ("strongly_prefer_A", "slightly_prefer_A"):
            rel, st = "prefer_original", ("strong" if "strongly" in pref else "slight")
        else:
            rel, st = pref, "tie"
    meq = v.get("meaning_equivalence", "unknown")
    return {
        "pair_id": v["pair_id"],
        "meaning_equivalence": meq,
        "cand_dumbed_down": dumbed,
        "relative_preference": rel,
        "preference_strength": st,
        "verified_win_or_tie": (meq == "intact" and not dumbed and rel in ("prefer_rewrite", "tie_high_craft")),
        "notes": v.get("notes", ""),
    }


VIEWER_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gadsby | Substack Deslopper Showcase &amp; 82-Post Leaderboard</title>
<style>
  :root {
    --bg: #f3f5f2;
    --card: #ffffff;
    --ink: #172426;
    --muted: #536669;
    --line: #d3ddd8;
    --accent: #145950;
    --good: #146c3a;
    --good-bg: #e6f6ec;
    --warn: #8a5600;
    --warn-bg: #fef4e2;
    --bad: #9e2620;
    --bad-bg: #fce9e8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink);
    font: 15.5px/1.6 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-variant-numeric: tabular-nums;
  }
  main { max-width: 1520px; margin: 0 auto; padding: 28px 24px 72px; }
  h1 { font: 700 clamp(25px, 2.7vw, 38px)/1.2 Georgia, serif; margin: 0 0 8px; }
  .lead { color: var(--muted); max-width: 980px; margin: 0 0 18px; }
  .tabs, .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; align-items: center; }
  button, select {
    border: 1px solid var(--line); background: var(--card); color: var(--ink);
    padding: 8px 14px; border-radius: 7px; font: 600 13.5px/1.2 system-ui, sans-serif; cursor: pointer;
  }
  button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .panel { background: var(--card); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; margin-bottom: 20px; }
  .panel-head {
    padding: 12px 18px; background: #eaf0ed; border-bottom: 1px solid var(--line);
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px; font-size: 14px;
  }
  .cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); }
  .col { padding: 18px 22px; border-right: 1px solid var(--line); }
  .col:last-child { border-right: 0; }
  .col h3 { margin: 0 0 10px; font-size: 14.5px; color: var(--accent); display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .md-render { font: 16px/1.68 Georgia, serif; color: #162123; }
  .md-render h1, .md-render h2, .md-render h3, .md-render h4 {
    font-family: system-ui, -apple-system, sans-serif; color: #13282a; margin: 16px 0 8px; line-height: 1.3;
  }
  .md-render h2 { font-size: 19px; border-bottom: 1px solid #edf2ef; padding-bottom: 4px; }
  .md-render h3 { font-size: 16.5px; }
  .md-render p { margin: 0 0 12px; }
  .md-render ul, .md-render ol { margin: 0 0 12px; padding-left: 22px; }
  .md-render li { margin-bottom: 5px; }
  .md-render code { font: 13.5px/1.4 ui-monospace, SFMono-Regular, Consolas, monospace; background: #eef2f0; padding: 1px 5px; border-radius: 4px; }
  .md-render pre { background: #192426; color: #eef4f2; padding: 12px; border-radius: 7px; overflow-x: auto; font-size: 13px; }
  .md-render pre code { background: transparent; color: inherit; padding: 0; }
  .md-render blockquote { border-left: 3px solid var(--accent); margin: 10px 0; padding: 4px 12px; color: #304648; background: #f7faf8; }
  .md-render a { color: var(--accent); }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font: 600 12px/1.4 system-ui, sans-serif; }
  .pill.good { background: var(--good-bg); color: var(--good); }
  .pill.warn { background: var(--warn-bg); color: var(--warn); }
  .pill.bad { background: var(--bad-bg); color: var(--bad); }
  .pill.neutral { background: #ebefed; color: #384c4f; }
  .smell-box { margin-top: 10px; padding: 8px 11px; background: #fdf5f4; border-left: 3px solid var(--bad); font-size: 12.8px; color: #5f1d19; }
  .judge-box { margin-top: 10px; padding: 9px 12px; background: #f5faf7; border-left: 3px solid var(--accent); font-size: 13.2px; color: #203537; }
  table { width: 100%; border-collapse: collapse; font-size: 13.8px; }
  th, td { padding: 8px 12px; border-bottom: 1px solid #e6ece8; text-align: right; }
  th:first-child, td:first-child, th:nth-child(3), td:nth-child(3), th:nth-child(8), td:nth-child(8), th:nth-child(9), td:nth-child(9) { text-align: left; }
  thead th { background: #eaf0ed; color: var(--accent); position: sticky; top: 0; }
  .hidden { display: none !important; }
</style>
</head>
<body>
<main>
  <h1>anthonymaio.substack.com &mdash; Slop Forensics &amp; Gadsby Voice Showcase</h1>
  <p class="lead">
    Analyzed all <strong>82 posts (183,109 prose words)</strong> on your Substack, separating your cleanest first-person
    engineering essays (<em>Sixty Thousand Kernels</em>: 0 tells in 1,483 words!) from the worst AI-slop offenders, and
    testing <strong>Aggressive</strong> vs. <strong>Surgical</strong> voice-grounded repairs on #1 and #6 Worst Offenders.
  </p>

  <div class="tabs">
    <button id="tab-p1" class="active" onclick="setTab('p1')">1. #1 Worst Offender: Your Model Doesn't Need to Re-Read (790w)</button>
    <button id="tab-p2" onclick="setTab('p2')">2. #6 Worst Offender: The Map Is Not the Territory (2,025w)</button>
    <button id="tab-lb" onclick="setTab('lb')">3. Full 82-Post Substack Slop Leaderboard</button>
  </div>

  <div class="controls" id="article-controls">
    <button id="mode-whole" class="active" onclick="setViewMode('whole')">Continuous Full-Article Side-by-Side</button>
    <button id="mode-sec" onclick="setViewMode('sections')">Section-by-Section + Flagged Tells &amp; Blind Critic Notes</button>
    <label style="margin-left:8px;font-weight:600;font-size:13.5px;">Columns:
      <select id="col-select" onchange="render()">
        <option value="orig_agg">Original vs Aggressive (2-column)</option>
        <option value="all3">Original vs Aggressive vs Surgical (3-column)</option>
        <option value="orig_surg">Original vs Surgical (2-column)</option>
      </select>
    </label>
  </div>

  <div id="view-article"></div>
  <div id="view-lb" class="hidden"></div>
</main>
<script>
const DATA = __PAYLOAD__;
let curTab = 'p1';
let viewMode = 'whole';

function esc(s) {
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function renderMd(md) {
  if (!md) return '';
  const blocks = md.trim().split(/\n{2,}/);
  let out = [];
  for (let b of blocks) {
    b = b.trim();
    if (!b) continue;
    if (b.startsWith('```')) {
      const code = b.replace(/^```[^\n]*\n?/, '').replace(/\n?```$/, '');
      out.push('<pre><code>' + esc(code) + '</code></pre>');
      continue;
    }
    if (b === '---') { out.push('<hr>'); continue; }
    const hm = b.match(/^(#{1,4})\s+(.*)$/);
    if (hm) {
      const lvl = hm[1].length;
      out.push(`<h${lvl}>${inlineMd(hm[2])}</h${lvl}>`);
      continue;
    }
    if (b.startsWith('>')) {
      const inner = b.split('\n').map(l => l.replace(/^>\s?/, '')).join(' ');
      out.push(`<blockquote>${inlineMd(inner)}</blockquote>`);
      continue;
    }
    const lines = b.split('\n');
    if (lines.every(l => /^\s*-\s+/.test(l))) {
      out.push('<ul>' + lines.map(l => '<li>' + inlineMd(l.replace(/^\s*-\s+/, '')) + '</li>').join('') + '</ul>');
      continue;
    }
    if (lines.every(l => /^\s*\d+\.\s+/.test(l))) {
      out.push('<ol>' + lines.map(l => '<li>' + inlineMd(l.replace(/^\s*\d+\.\s+/, '')) + '</li>').join('') + '</ol>');
      continue;
    }
    out.push('<p>' + inlineMd(lines.join(' ')) + '</p>');
  }
  return out.join('\n');
}

function inlineMd(s) {
  let t = esc(s);
  t = t.replace(/`([^`]+)`/g, '<code>$1</code>');
  t = t.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  t = t.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  t = t.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  return t;
}

function setTab(t) {
  curTab = t;
  for (const id of ['p1', 'p2', 'lb']) {
    document.getElementById('tab-' + id).classList.toggle('active', id === t);
  }
  document.getElementById('article-controls').classList.toggle('hidden', t === 'lb');
  document.getElementById('view-article').classList.toggle('hidden', t === 'lb');
  document.getElementById('view-lb').classList.toggle('hidden', t !== 'lb');
  render();
}

function setViewMode(m) {
  viewMode = m;
  document.getElementById('mode-whole').classList.toggle('active', m === 'whole');
  document.getElementById('mode-sec').classList.toggle('active', m === 'sections');
  render();
}

function renderJudge(bj) {
  if (!bj) return '';
  const cls = bj.verified_win_or_tie ? 'good' : 'warn';
  return `<div class="judge-box">
    <span class="pill ${cls}">Blind Gemini: ${esc(bj.relative_preference)} (${esc(bj.preference_strength)})</span>
    <span class="pill ${bj.meaning_equivalence === 'intact' ? 'good' : 'warn'}">Contract: ${esc(bj.meaning_equivalence)}</span>
    <span class="pill ${bj.cand_dumbed_down ? 'bad' : 'good'}">${bj.cand_dumbed_down ? 'Dumbed Down' : 'Mature Practitioner Register'}</span>
    <div style="margin-top:5px">${esc(bj.notes)}</div>
  </div>`;
}

function renderArticle(doc) {
  const colsMode = document.getElementById('col-select').value;
  const showAgg = colsMode !== 'orig_surg';
  const showSurg = colsMode !== 'orig_agg';

  const od = doc.orig_full_diag;
  const ad = doc.agg_full_diag;
  const sd = doc.surg_full_diag;

  let headBanner = `<div class="panel"><div class="panel-head">
    <div><strong>${esc(doc.title)}</strong> &middot; <a href="${esc(doc.url)}" target="_blank">${esc(doc.slug)}</a></div>
    <div>
      <span class="pill bad">Original: ${od.deslopper_total} tells (${od.deslopper_errors} err / ${od.deslopper_warns} warn), ${od.trailing_ing_count} -ing</span>
      <span class="pill good">Aggressive (${doc.agg_edit_pct}% edit): ${ad.deslopper_total} tells, ${ad.trailing_ing_count} -ing, ${doc.agg_blind_wins}/${doc.n_judged_sections} blind wins</span>
      <span class="pill good">Surgical (${doc.surg_edit_pct}% edit): ${sd.deslopper_total} tells, ${sd.trailing_ing_count} -ing, ${doc.surg_blind_wins}/${doc.n_judged_sections} blind wins</span>
    </div>
  </div>`;

  if (viewMode === 'whole') {
    let html = headBanner + `<div class="cols">
      <div class="col">
        <h3>Original Substack Post <span class="pill bad">${od.deslopper_total} tells</span></h3>
        <div class="md-render">${renderMd(doc.orig_full_md)}</div>
      </div>`;
    if (showAgg) {
      html += `<div class="col">
        <h3>Gadsby Aggressive Voice Rewrite <span class="pill good">${ad.deslopper_total} tells &middot; ${doc.agg_edit_pct}% edit</span></h3>
        <div class="md-render">${renderMd(doc.agg_full_md)}</div>
      </div>`;
    }
    if (showSurg) {
      html += `<div class="col">
        <h3>Gadsby Surgical Repair <span class="pill good">${sd.deslopper_total} tells &middot; ${doc.surg_edit_pct}% edit</span></h3>
        <div class="md-render">${renderMd(doc.surg_full_md)}</div>
      </div>`;
    }
    html += `</div></div>`;
    document.getElementById('view-article').innerHTML = html;
    return;
  }

  let html = headBanner + `</div>`;
  for (const sec of doc.sections) {
    const sod = sec.orig_diag;
    const smellsStr = sod.smells.map(s => `${s.name}("${s.context.trim()}")`).join(' · ');
    html += `<div class="panel">
      <div class="panel-head">
        <div><strong>Section ${sec.section_idx}</strong></div>
        <div>Original smells: ${sod.deslopper_total} tells, ${sod.trailing_ing_count} trailing -ing</div>
      </div>
      <div class="cols">
        <div class="col">
          <h3>Original <span class="pill ${sod.deslopper_total ? 'bad' : 'neutral'}">${sod.deslopper_total} tells</span></h3>
          <div class="md-render">${renderMd(sec.orig_markdown)}</div>
          ${smellsStr ? `<div class="smell-box"><strong>Flagged by deslopper:</strong> ${esc(smellsStr)}</div>` : ''}
        </div>`;
    if (showAgg) {
      html += `<div class="col">
        <h3>Aggressive Voice Rewrite <span class="pill neutral">${sec.agg_edit_pct}% edit</span> <span class="pill good">${sec.agg_diag.deslopper_total} tells</span></h3>
        <div class="md-render">${renderMd(sec.aggressive)}</div>
        ${renderJudge(sec.agg_blind_judge)}
      </div>`;
    }
    if (showSurg) {
      html += `<div class="col">
        <h3>Surgical Repair <span class="pill neutral">${sec.surg_edit_pct}% edit</span> <span class="pill good">${sec.surg_diag.deslopper_total} tells</span></h3>
        <div class="md-render">${renderMd(sec.surgical)}</div>
        ${renderJudge(sec.surg_blind_judge)}
      </div>`;
    }
    html += `</div></div>`;
  }
  document.getElementById('view-article').innerHTML = html;
}

function renderLeaderboard() {
  const rows = DATA.leaderboard.all_posts_ranked;
  let html = `<div class="panel" style="overflow-x:auto"><table><thead><tr>
    <th>Rank</th><th>Date</th><th>Post Title</th><th>Prose Words</th>
    <th>Tells (Err/Warn)</th><th>Trailing -ing</th><th>Slop Score / 1kw</th>
    <th>Assigned Split</th><th>Top Flagged Tells</th>
  </tr></thead><tbody>`;
  rows.forEach((r, i) => {
    const cls = r.composite_slop_score >= 12 ? 'bad' : (r.composite_slop_score >= 4 ? 'warn' : 'good');
    const tt = (r.top_tells || []).slice(0, 4).map(x => `${x[0]}(${x[1]})`).join(', ');
    html += `<tr>
      <td>${i + 1}</td>
      <td>${esc(r.post_date)}</td>
      <td><a href="${esc(r.url)}" target="_blank" rel="noopener"><strong>${esc(r.title)}</strong></a></td>
      <td>${r.prose_words.toLocaleString()}</td>
      <td><strong>${r.total_tells}</strong> (${r.error_tells}/${r.warn_tells})</td>
      <td>${r.trailing_ing_clauses}</td>
      <td><span class="pill ${cls}">${r.composite_slop_score}</span></td>
      <td><code>${esc(r.split)}</code></td>
      <td style="font-size:12.5px;color:var(--muted)">${esc(tt)}</td>
    </tr>`;
  });
  html += `</tbody></table></div>`;
  document.getElementById('view-lb').innerHTML = html;
}

function render() {
  if (curTab === 'p1') renderArticle(DATA.posts[0]);
  else if (curTab === 'p2') renderArticle(DATA.posts[1]);
  else renderLeaderboard();
}
render();
</script>
</body>
</html>
"""


def build_report():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lb = json.loads((OUT_DIR / "leaderboard.json").read_text(encoding="utf-8"))
    meta_by_slug = {r["slug"]: r for r in lb["all_posts_ranked"]}
    key_map = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    verdicts = [json.loads(line) for line in VERDICTS_PATH.open(encoding="utf-8") if line.strip()]

    judge_lookup = {}
    for v in verdicts:
        ke = key_map[v["pair_id"]]
        judge_lookup[(ke["slug"], ke["section_idx"], ke["mode"])] = unblind(v, ke)

    posts_payload = []
    md_summary_rows = []

    for rf in REWRITE_FILES:
        doc = json.loads(rf.read_text(encoding="utf-8"))
        slug = doc["slug"]
        hdr = doc["header_markdown"].strip()
        orig_full = hdr + "\n\n" + "\n\n".join(s["orig_markdown"].strip() for s in doc["sections"])
        agg_full = hdr + "\n\n" + "\n\n".join(s["aggressive"].strip() for s in doc["sections"])
        surg_full = hdr + "\n\n" + "\n\n".join(s["surgical"].strip() for s in doc["sections"])

        (OUT_DIR / f"{slug}.original.md").write_text(orig_full + "\n", encoding="utf-8")
        (OUT_DIR / f"{slug}.aggressive.md").write_text(agg_full + "\n", encoding="utf-8")
        (OUT_DIR / f"{slug}.surgical.md").write_text(surg_full + "\n", encoding="utf-8")

        sec_records = []
        n_judged = 0
        agg_wins = agg_intact = agg_adult = 0
        surg_wins = surg_intact = surg_adult = 0

        for s in doc["sections"]:
            sidx = s["section_idx"]
            abj = judge_lookup.get((slug, sidx, "aggressive"))
            sbj = judge_lookup.get((slug, sidx, "surgical"))
            if abj:
                n_judged += 1
                agg_wins += int(abj["relative_preference"] == "prefer_rewrite")
                agg_intact += int(abj["meaning_equivalence"] == "intact")
                agg_adult += int(not abj["cand_dumbed_down"])
            if sbj:
                surg_wins += int(sbj["relative_preference"] == "prefer_rewrite")
                surg_intact += int(sbj["meaning_equivalence"] == "intact")
                surg_adult += int(not sbj["cand_dumbed_down"])

            sec_records.append(
                {
                    "section_idx": sidx,
                    "content_contract": s.get("content_contract", []),
                    "orig_markdown": s["orig_markdown"].strip(),
                    "aggressive": s["aggressive"].strip(),
                    "surgical": s["surgical"].strip(),
                    "orig_diag": lint_md_detailed(s["orig_markdown"]),
                    "agg_diag": lint_md_detailed(s["aggressive"]),
                    "surg_diag": lint_md_detailed(s["surgical"]),
                    "agg_edit_pct": word_edit_pct(s["orig_markdown"], s["aggressive"]),
                    "surg_edit_pct": word_edit_pct(s["orig_markdown"], s["surgical"]),
                    "agg_blind_judge": abj,
                    "surg_blind_judge": sbj,
                }
            )

        od = lint_md_detailed(orig_full)
        ad = lint_md_detailed(agg_full)
        sd = lint_md_detailed(surg_full)
        pmeta = meta_by_slug[slug]

        post_obj = {
            "slug": slug,
            "title": pmeta["title"],
            "url": pmeta["url"],
            "orig_full_md": orig_full,
            "agg_full_md": agg_full,
            "surg_full_md": surg_full,
            "orig_full_diag": od,
            "agg_full_diag": ad,
            "surg_full_diag": sd,
            "agg_edit_pct": word_edit_pct(orig_full, agg_full),
            "surg_edit_pct": word_edit_pct(orig_full, surg_full),
            "n_judged_sections": n_judged,
            "agg_blind_wins": agg_wins,
            "agg_blind_intact": agg_intact,
            "agg_blind_adult": agg_adult,
            "surg_blind_wins": surg_wins,
            "surg_blind_intact": surg_intact,
            "surg_blind_adult": surg_adult,
            "sections": sec_records,
        }
        posts_payload.append(post_obj)
        md_summary_rows.append(post_obj)

    payload = {"posts": posts_payload, "leaderboard": lb}
    (OUT_DIR / "showcase_data.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "review.html").write_text(VIEWER_HTML.replace("__PAYLOAD__", json.dumps(payload)), encoding="utf-8")

    md_lines = [
        "# Substack Taste-Lock Showcase (`anthonymaio.substack.com`)",
        "",
        "Side-by-side viewer: `results/substack-pilot-1227/review.html` | Full 82-post forensics: `results/substack-pilot-1227/LEADERBOARD.md`",
        "",
        "| Post | Version | Word Edit % | `deslopper` Tells (`err`/`warn`) | Trailing `-ing` | URLs Preserved | Blind Gemini Prefer Rewrite | Blind Contract Intact | Blind Adult Register |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in md_summary_rows:
        od, ad, sd = p["orig_full_diag"], p["agg_full_diag"], p["surg_full_diag"]
        nj = p["n_judged_sections"]
        md_lines.append(
            f"| **{p['title']}** | Original Substack | — | **{od['deslopper_total']}** ({od['deslopper_errors']}/{od['deslopper_warns']}) | **{od['trailing_ing_count']}** | {len(od['urls'])}/{len(od['urls'])} | — | — | — |"
        )
        md_lines.append(
            f"| **{p['title']}** | **Aggressive Voice Rewrite** | {p['agg_edit_pct']}% | **{ad['deslopper_total']}** ({ad['deslopper_errors']}/{ad['deslopper_warns']}) | **{ad['trailing_ing_count']}** | {len(ad['urls'])}/{len(od['urls'])} | **{p['agg_blind_wins']}/{nj}** | **{p['agg_blind_intact']}/{nj}** | **{p['agg_blind_adult']}/{nj}** |"
        )
        md_lines.append(
            f"| **{p['title']}** | **Surgical Repair** | {p['surg_edit_pct']}% | **{sd['deslopper_total']}** ({sd['deslopper_errors']}/{sd['deslopper_warns']}) | **{sd['trailing_ing_count']}** | {len(sd['urls'])}/{len(od['urls'])} | **{p['surg_blind_wins']}/{nj}** | **{p['surg_blind_intact']}/{nj}** | **{p['surg_blind_adult']}/{nj}** |"
        )

    (OUT_DIR / "RESULTS.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'RESULTS.md'} and {OUT_DIR / 'review.html'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-blind", action="store_true")
    ap.add_argument("--build-report", action="store_true")
    args = ap.parse_args()
    if args.prep_blind:
        prep_blind()
    if args.build_report:
        build_report()


if __name__ == "__main__":
    main()
