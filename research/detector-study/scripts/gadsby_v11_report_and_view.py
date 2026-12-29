"""Unblind Gadsby-Gemma4 v1.1 36-pair Gemini Critic verdicts and update
`results/gadsby-gemma4-v1/RESULTS.md`, `review.html`, `final_summary.json`, and `heldout_<slug>.gadsby.md`
with a full v1 vs. v1.1 side-by-side ablation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
RUN_DIR = ROOT / "runs/gadsby-gemma4-v1"
OUT_DIR = STUDY / "results/gadsby-gemma4-v1"

from gadsby_v1_report_and_view import unblind


HTML_VIEWER_V11 = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gadsby-Gemma4 v1.1 | Held-Out Substack Worst-Offenders Evaluation</title>
<style>
  :root {
    --bg: #f3f5f2; --card: #ffffff; --ink: #172426; --muted: #536669;
    --line: #d3ddd8; --accent: #145950;
    --good: #146c3a; --good-bg: #e6f6ec;
    --warn: #8a5600; --warn-bg: #fef4e2;
    --bad: #9e2620; --bad-bg: #fce9e8;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font: 15.5px/1.6 system-ui, -apple-system, sans-serif; font-variant-numeric: tabular-nums; }
  main { max-width: 1620px; margin: 0 auto; padding: 28px 24px 72px; }
  h1 { font: 700 clamp(25px, 2.7vw, 38px)/1.2 Georgia, serif; margin: 0 0 8px; }
  .lead { color: var(--muted); max-width: 1080px; margin: 0 0 18px; }
  .summary-card, .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; margin-bottom: 18px; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th, td { padding: 9px 12px; border-bottom: 1px solid #e6ece8; text-align: right; }
  th:first-child, td:first-child { text-align: left; font-weight: 600; }
  thead th { background: #eaf0ed; color: var(--accent); }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 16px; }
  select, button { border: 1px solid var(--line); background: var(--card); color: var(--ink); padding: 8px 13px; border-radius: 7px; font: 600 13.5px/1.2 system-ui, sans-serif; cursor: pointer; }
  .card-head { padding: 11px 18px; background: #eaf0ed; border-bottom: 1px solid var(--line); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; font-size: 14px; }
  .cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); }
  .col { padding: 18px 20px; border-right: 1px solid var(--line); }
  .col:last-child { border-right: 0; }
  .col h3 { margin: 0 0 10px; font-size: 14.5px; color: var(--accent); display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .md-render { font: 15.8px/1.66 Georgia, serif; color: #162123; }
  .md-render h1, .md-render h2, .md-render h3, .md-render h4 { font-family: system-ui, sans-serif; color: #13282a; margin: 14px 0 8px; line-height: 1.3; }
  .md-render h2 { font-size: 18px; border-bottom: 1px solid #edf2ef; padding-bottom: 4px; }
  .md-render p { margin: 0 0 11px; }
  .md-render ul, .md-render ol { margin: 0 0 11px; padding-left: 22px; }
  .md-render code { font: 13.5px/1.4 ui-monospace, Consolas, monospace; background: #eef2f0; padding: 1px 5px; border-radius: 4px; }
  .md-render a { color: var(--accent); }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font: 600 12px/1.4 system-ui, sans-serif; }
  .pill.good { background: var(--good-bg); color: var(--good); }
  .pill.warn { background: var(--warn-bg); color: var(--warn); }
  .pill.bad { background: var(--bad-bg); color: var(--bad); }
  .pill.neutral { background: #ebefed; color: #384c4f; }
  .note-box { margin-top: 10px; padding: 8px 12px; background: #f5faf7; border-left: 3px solid var(--accent); font-size: 13px; }
</style>
</head>
<body>
<main>
  <h1>Gadsby-Gemma4 v1.1 &mdash; Strictly Held-Out Substack Worst-Offenders Repair</h1>
  <p class="lead">
    Local <code>google/gemma-4-E4B-it</code> Dual Rank-16 LoRA (<code>adapter_sft</code> + <code>adapter_dpo</code>) with
    lossless <code>https://u.gadsby/k</code> URL/code masking, structure-aware paragraph routing, and paragraph-window
    <code>DeBERTa-v3</code> NLI candidate selection across <strong>18 unseen Worst-Offender sections from 5 held-out Substack posts</strong>.
  </p>

  <div class="summary-card" id="summary-box"></div>

  <div class="controls">
    <label style="font-weight:600;font-size:13.5px;">Held-Out Post:
      <select id="post-filter" onchange="renderCards()">
        <option value="all">All 5 Held-Out Substack Posts (18 sections)</option>
      </select>
    </label>
    <button id="toggle-untuned" onclick="toggleCol('untuned')">Show Untuned Gemma-4-E4B-it: OFF</button>
    <button id="toggle-v1" onclick="toggleCol('v1')">Show Gadsby v1 (Pre-Fix): ON</button>
  </div>

  <div id="cards"></div>
</main>
<script>
const DATA = __PAYLOAD__;
let showUntuned = false;
let showV1 = true;

function esc(s) { return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function inlineMd(s) {
  let t = esc(s);
  t = t.replace(/`([^`]+)`/g, '<code>$1</code>');
  t = t.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  t = t.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  t = t.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  return t;
}
function renderMd(md) {
  if (!md) return '';
  return md.trim().split(/\n{2,}/).map(b => {
    b = b.trim();
    if (!b) return '';
    if (b === '---') return '<hr>';
    const hm = b.match(/^(#{1,4})\s+(.*)$/);
    if (hm) return `<h${hm[1].length}>${inlineMd(hm[2])}</h${hm[1].length}>`;
    const lines = b.split('\n');
    if (lines.every(l => /^\s*-\s+/.test(l))) return '<ul>' + lines.map(l => '<li>' + inlineMd(l.replace(/^\s*-\s+/, '')) + '</li>').join('') + '</ul>';
    if (lines.every(l => /^\s*\d+\.\s+/.test(l))) return '<ol>' + lines.map(l => '<li>' + inlineMd(l.replace(/^\s*\d+\.\s+/, '')) + '</li>').join('') + '</ol>';
    return '<p>' + inlineMd(lines.join(' ')) + '</p>';
  }).join('\n');
}

function init() {
  const sel = document.getElementById('post-filter');
  const slugs = [...new Set(DATA.sections.map(s => s.slug))];
  for (const sl of slugs) {
    const title = DATA.sections.find(s => s.slug === sl).title;
    const cnt = DATA.sections.filter(s => s.slug === sl).length;
    const opt = document.createElement('option');
    opt.value = sl;
    opt.textContent = `${title} (${cnt} sections)`;
    sel.appendChild(opt);
  }
  renderSummary();
  renderCards();
}

function toggleCol(which) {
  if (which === 'untuned') {
    showUntuned = !showUntuned;
    document.getElementById('toggle-untuned').textContent = `Show Untuned Gemma-4-E4B-it: ${showUntuned ? 'ON' : 'OFF'}`;
  } else {
    showV1 = !showV1;
    document.getElementById('toggle-v1').textContent = `Show Gadsby v1 (Pre-Fix): ${showV1 ? 'ON' : 'OFF'}`;
  }
  renderCards();
}

function renderSummary() {
  const rows = DATA.table_rows;
  let html = `<table><thead><tr>
    <th>Model / Mode (18 Unseen Held-Out Sections)</th>
    <th>0-Tell Clean</th>
    <th>100% URLs Intact</th>
    <th>Remaining Tells (Err/Warn)</th>
    <th>Remaining -ing</th>
    <th>Mean Edit %</th>
    <th>Avg Word Len</th>
    <th>No-Harm Churn</th>
    <th>Blind Win vs Orig</th>
    <th>Blind Win vs Untuned -it</th>
  </tr></thead><tbody>`;
  for (const r of rows) {
    html += `<tr>
      <td>${esc(r.label)}</td>
      <td><strong>${esc(r.clean_str)}</strong></td>
      <td>${esc(r.url_str)}</td>
      <td><strong>${r.tells}</strong> (${r.err}/${r.warn})</td>
      <td><strong>${r.ing}</strong></td>
      <td>${esc(r.edit_str)}</td>
      <td>${r.wlen}</td>
      <td>${esc(r.noharm_str)}</td>
      <td><strong>${esc(r.win_orig)}</strong></td>
      <td><strong>${esc(r.win_untuned)}</strong></td>
    </tr>`;
  }
  html += `</tbody></table>`;
  document.getElementById('summary-box').innerHTML = html;
}

function renderCards() {
  const pf = document.getElementById('post-filter').value;
  const secs = DATA.sections.filter(s => pf === 'all' || s.slug === pf);
  let html = '';
  for (const s of secs) {
    const jo11 = s.v11_blind_vs_orig;
    const ju11 = s.v11_blind_vs_untuned;
    const jo1 = s.v1_blind_vs_orig;
    html += `<div class="card">
      <div class="card-head">
        <div><strong>${esc(s.title)}</strong> &middot; Section ${s.section_idx} (<code>${esc(s.id)}</code>) &middot; <span class="pill neutral">Route: ${esc(s.v11_route)}</span></div>
        <div>
          <span class="pill bad">Orig: ${s.orig_tells} tells, ${s.orig_ing} -ing</span>
          <span class="pill warn">v1: ${s.v1.diag.deslopper_total} tells, ${s.v1.diag.trailing_ing_count} -ing</span>
          <span class="pill ${s.v11.verified_clean ? 'good' : 'warn'}">v1.1: ${s.v11.diag.deslopper_total} tells, ${s.v11.diag.trailing_ing_count} -ing (${s.v11.word_edit_pct}% edit, NLI ${s.v11.nli.composite.toFixed(2)})</span>
        </div>
      </div>
      <div class="cols">
        <div class="col">
          <h3>Original Held-Out Section <span class="pill bad">${s.orig_tells} tells</span></h3>
          <div class="md-render">${renderMd(s.orig_markdown)}</div>
        </div>
        ${showUntuned ? `<div class="col">
          <h3>Untuned gemma-4-E4B-it <span class="pill ${s.untuned.verified_clean ? 'good' : 'warn'}">${s.untuned.diag.deslopper_total} tells &middot; ${s.untuned.word_edit_pct}% edit</span></h3>
          <div class="md-render">${renderMd(s.untuned.text)}</div>
        </div>` : ''}
        ${showV1 ? `<div class="col">
          <h3>Gadsby-Gemma4 v1 (DPO Raw) <span class="pill ${s.v1.verified_clean ? 'good' : 'warn'}">${s.v1.diag.deslopper_total} tells &middot; ${s.v1.word_edit_pct}% edit</span></h3>
          <div class="md-render">${renderMd(s.v1.text)}</div>
          ${jo1 ? `<div class="note-box"><span class="pill ${jo1.winner === 'gadsby' ? 'good' : 'warn'}">v1 Blind vs Orig: ${esc(jo1.winner)} (${esc(jo1.strength)})</span> <span class="pill neutral">${esc(jo1.meaning_equivalence)}</span><div style="margin-top:4px">${esc(jo1.notes)}</div></div>` : ''}
        </div>` : ''}
        <div class="col">
          <h3>Gadsby-Gemma4 v1.1 (URL-Masked + NLI + Router) <span class="pill ${s.v11.verified_clean ? 'good' : 'warn'}">${s.v11.diag.deslopper_total} tells &middot; ${s.v11.word_edit_pct}% edit</span></h3>
          <div class="md-render">${renderMd(s.v11.text)}</div>
          ${jo11 ? `<div class="note-box"><span class="pill ${jo11.winner === 'gadsby' ? 'good' : 'warn'}">v1.1 Blind vs Orig: ${esc(jo11.winner)} (${esc(jo11.strength)})</span> <span class="pill neutral">Contract: ${esc(jo11.meaning_equivalence)}</span><div style="margin-top:4px">${esc(jo11.notes)}</div></div>` : ''}
          ${ju11 ? `<div class="note-box"><span class="pill ${ju11.winner === 'gadsby' ? 'good' : 'warn'}">v1.1 Blind vs Untuned -it: ${esc(ju11.winner)} (${esc(ju11.strength)})</span> <span class="pill neutral">Contract: ${esc(ju11.meaning_equivalence)}</span><div style="margin-top:4px">${esc(ju11.notes)}</div></div>` : ''}
        </div>
      </div>
    </div>`;
  }
  document.getElementById('cards').innerHTML = html;
}
init();
</script>
</body>
</html>
"""


def _count_url_pass(slop_results: list[dict], key: str) -> str:
    n = len(slop_results)
    ok = sum(1 for x in slop_results if not any(i.startswith("missing_urls") for i in x[key]["issues"]))
    return f"{ok}/{n}"


def main():
    ev1 = json.loads((OUT_DIR / "eval_generations.json").read_text(encoding="utf-8"))
    ev11 = json.loads((OUT_DIR / "eval_v11_generations.json").read_text(encoding="utf-8"))

    bkey1 = json.loads((RUN_DIR / "blind_heldout_key.json").read_text(encoding="utf-8"))
    verdicts1 = [json.loads(ln) for ln in (RUN_DIR / "blind_heldout_verdicts.jsonl").open(encoding="utf-8") if ln.strip()]
    by_v1 = {(bkey1[v["pair_id"]]["section_id"], bkey1[v["pair_id"]]["comparison"]): unblind(v, bkey1[v["pair_id"]]) for v in verdicts1}

    bkey11 = json.loads((RUN_DIR / "blind_v11_heldout_key.json").read_text(encoding="utf-8"))
    verdicts11 = [json.loads(ln) for ln in (RUN_DIR / "blind_v11_heldout_verdicts.jsonl").open(encoding="utf-8") if ln.strip()]
    by_v11 = {(bkey11[v["pair_id"]]["section_id"], bkey11[v["pair_id"]]["comparison"]): unblind(v, bkey11[v["pair_id"]]) for v in verdicts11}

    rec_key1 = ev1["recommended_checkpoint"]
    untuned_map = {x["id"]: x["best3"] for x in ev1["arms"]["untuned_gemma4_it"]["slop_results"]}
    v1_map = {x["id"]: x["best3"] for x in ev1["arms"][rec_key1]["slop_results"]}
    v11_map = {x["id"]: x["best3"] for x in ev11["slop_results"]}
    v11_route_map = {x["id"]: f"{x['route']} ({x['n_chunks']}ch)" for x in ev11["slop_results"]}

    def _win_summary(by_dict: dict, cmp_name: str, with_adult: bool = False) -> tuple[str, int, int, int]:
        items = [by_dict[(r["id"], cmp_name)] for r in ev1["heldout_inputs"] if (r["id"], cmp_name) in by_dict]
        w = sum(1 for x in items if x["winner"] == "gadsby")
        t = sum(1 for x in items if x["winner"] == "tie")
        l = len(items) - w - t
        ad = sum(1 for x in items if not x["gadsby_dumbed_down"])
        s = f"{w}W-{t}T-{l}L" + (f" ({ad}/{len(items)} adult)" if with_adult else "")
        return s, w, t, l

    v1_wo_str, v1_wo, _, _ = _win_summary(by_v1, "gadsby_vs_original", with_adult=True)
    v1_wu_str, v1_wu, _, _ = _win_summary(by_v1, "gadsby_vs_untuned_it")
    v11_wo_str, v11_wo, v11_to, v11_lo = _win_summary(by_v11, "gadsby_vs_original", with_adult=True)
    v11_wu_str, v11_wu, v11_tu, v11_lu = _win_summary(by_v11, "gadsby_vs_untuned_it")

    orig_st = ev1["orig_heldout_stats"]
    orig_err = sum(r["diagnostics"]["deslopper_errors"] for r in ev1["heldout_inputs"])
    orig_warn = sum(r["diagnostics"]["deslopper_warns"] for r in ev1["heldout_inputs"])
    orig_wlen = round(sum(r["diagnostics"]["avg_word_len"] for r in ev1["heldout_inputs"]) / len(ev1["heldout_inputs"]), 3)

    table_rows = [
        {
            "label": "Original Held-Out Substack Worst Offenders",
            "clean_str": f"0/{orig_st['n']}",
            "url_str": f"{orig_st['n']}/{orig_st['n']}",
            "tells": orig_st["total_tells"],
            "err": orig_err,
            "warn": orig_warn,
            "ing": orig_st["total_trailing_ing"],
            "edit_str": "—",
            "wlen": orig_wlen,
            "noharm_str": "—",
            "win_orig": "—",
            "win_untuned": "—",
        }
    ]
    for arm_key, label_base in (
        ("untuned_gemma4_it", "Untuned google/gemma-4-E4B-it"),
        ("gadsby_gemma4_sft", "Gadsby-Gemma4 SFT (Rank-16 LoRA)"),
        ("gadsby_gemma4_dpo", "Gadsby-Gemma4 v1 (SFT + 3-Way DPO)"),
    ):
        arm_obj = ev1["arms"][arm_key]
        arm = arm_obj["summary"]
        nh = f"{arm['noharm_surgical_greedy']['mean_word_edit_pct']}%"
        for mkey, mtag in (("slop_greedy", "1-shot greedy"), ("slop_best3", "best-of-4 lint")):
            sm = arm[mkey]
            is_v1_aud = arm_key == rec_key1 and mkey == "slop_best3"
            table_rows.append(
                {
                    "label": f"{label_base} ({mtag})",
                    "clean_str": f"{sm['verified_0tell_clean']}/{sm['n']}",
                    "url_str": _count_url_pass(arm_obj["slop_results"], "greedy" if mkey == "slop_greedy" else "best3"),
                    "tells": sm["total_tells_remaining"],
                    "err": sm["error_tells_remaining"],
                    "warn": sm["warn_tells_remaining"],
                    "ing": sm["trailing_ing_remaining"],
                    "edit_str": f"{sm['mean_word_edit_pct']}%",
                    "wlen": sm["mean_avg_word_len"],
                    "noharm_str": nh if mkey == "slop_greedy" else "—",
                    "win_orig": v1_wo_str if is_v1_aud else "—",
                    "win_untuned": v1_wu_str if is_v1_aud else "—",
                }
            )

    sm11 = ev11["summary"]["slop_best3"]
    nh11 = f"{ev11['summary']['noharm_surgical_greedy']['mean_word_edit_pct']}%"
    table_rows.append(
        {
            "label": "Gadsby-Gemma4 v1.1 (URL-Masked + Dual-Adapter Router + NLI)",
            "clean_str": f"{sm11['verified_0tell_clean']}/{sm11['n']}",
            "url_str": f"{sm11['zero_missing_urls']}/{sm11['n']}",
            "tells": sm11["total_tells_remaining"],
            "err": sm11["error_tells_remaining"],
            "warn": sm11["warn_tells_remaining"],
            "ing": sm11["trailing_ing_remaining"],
            "edit_str": f"{sm11['mean_word_edit_pct']}%",
            "wlen": sm11["mean_avg_word_len"],
            "noharm_str": nh11,
            "win_orig": v11_wo_str,
            "win_untuned": v11_wu_str,
        }
    )

    sec_cards = []
    by_post = defaultdict(list)
    for r in ev1["heldout_inputs"]:
        sid = r["id"]
        card = {
            "id": sid,
            "slug": r["slug"],
            "title": r["title"],
            "url": r["url"],
            "section_idx": r["section_idx"],
            "orig_markdown": r["orig_markdown"],
            "orig_tells": r["diagnostics"]["deslopper_total"],
            "orig_ing": r["diagnostics"]["trailing_ing_count"],
            "untuned": untuned_map[sid],
            "v1": v1_map[sid],
            "v11": v11_map[sid],
            "v11_route": v11_route_map[sid],
            "v1_blind_vs_orig": by_v1.get((sid, "gadsby_vs_original")),
            "v1_blind_vs_untuned": by_v1.get((sid, "gadsby_vs_untuned_it")),
            "v11_blind_vs_orig": by_v11.get((sid, "gadsby_vs_original")),
            "v11_blind_vs_untuned": by_v11.get((sid, "gadsby_vs_untuned_it")),
        }
        sec_cards.append(card)
        by_post[r["slug"]].append((r["header_markdown"], card))

    for slug, items in by_post.items():
        hdr = items[0][0]
        md_out = hdr + "\n\n" + "\n\n".join(c["v11"]["text"] for _, c in items) + "\n"
        (OUT_DIR / f"heldout_{slug}.gadsby.md").write_text(md_out, encoding="utf-8")

    payload = {
        "recommended_checkpoint": "gadsby_gemma4_v11",
        "table_rows": table_rows,
        "sections": sec_cards,
    }
    (OUT_DIR / "final_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "review.html").write_text(HTML_VIEWER_V11.replace("__PAYLOAD__", json.dumps(payload)), encoding="utf-8")

    v1_floss = sum(1 for r in ev1["heldout_inputs"] if by_v1[(r["id"], "gadsby_vs_original")]["meaning_equivalence"] == "factual_loss")
    v11_floss = sum(1 for r in ev1["heldout_inputs"] if by_v11[(r["id"], "gadsby_vs_original")]["meaning_equivalence"] == "factual_loss")

    md = [
        "# Gadsby-Gemma4 v1 & v1.1 — Local `google/gemma-4-E4B-it` LoRA Evaluation on Strictly Held-Out Substack Worst Offenders",
        "",
        "- **Hardware & Training:** Trained locally in native BF16 on an **RTX 4080 (`16 GB` VRAM, `10.73 GB` peak training VRAM, `9.95 GB` dual-adapter + NLI inference VRAM)** with zero Colab dependency.",
        "- **Saved Checkpoints:** `runs/gadsby-gemma4-v1/adapter_sft` and `runs/gadsby-gemma4-v1/adapter_dpo`.",
        "- **Interactive 4-Way Viewer (`Original` / `Untuned -it` / `v1` / `v1.1`):** `results/gadsby-gemma4-v1/review.html`",
        "- **Holdout Integrity:** Evaluated on **18 strictly held-out Worst-Offender sections across 5 unseen Substack posts** (`74` original `deslopper` tells, `19` trailing `-ing` clauses, `58` unique URLs) + **4 unseen `0`-tell clean sections** for no-harm testing (`0` post overlap with training or voice exemplars).",
        "",
        "## 1. Full Ablation Table (`n=18` Unseen Held-Out Sections + `n=4` Unseen Clean No-Harm Sections)",
        "",
        "| Model / Mode | 0-Tell Clean | 100% URLs Intact | Remaining Tells (`err`/`warn`) | Remaining `-ing` | Mean Edit % | Avg Word Len | No-Harm Churn | **Blind Win vs Original** | **Blind Win vs Untuned `-it`** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table_rows:
        md.append(
            f"| {r['label']} | **{r['clean_str']}** | **{r['url_str']}** | **{r['tells']}** ({r['err']}/{r['warn']}) | **{r['ing']}** | "
            f"{r['edit_str']} | {r['wlen']} | {r['noharm_str']} | **{r['win_orig']}** | **{r['win_untuned']}** |"
        )

    md.extend(
        [
            "",
            "## 2. What `v1.1` Changed (Zero Retraining) & Impact",
            "",
            f"1. **Lossless `https://u.gadsby/k` URL + Fenced-Code Masking & Dynamic `max_new_tokens`:** Saved `5,428` characters of raw query-string URLs across the 18 held-out sections, lifting **100%-URL-intact sections from `15/18` (`v1`) to `{sm11['zero_missing_urls']}/18` (`v1.1`)** and eliminating mid-URL `920`-token truncations.",
            "2. **Structure-Aware Dual-Adapter Routing (`passthrough` / `structural_aggressive` / `cohesive_surgical`):**",
            "   - Clean `0`-tell sections take `passthrough` (**`0.0%` no-harm churn**, vs `33.2%` on untuned `-it` and `38.2%` on raw DPO).",
            "   - Template/bullet-wall sections (`**Detail:** / **ELI5:**`, `- **Bold:**` lists, or `>=2` error tells) run `structural_aggressive` (`adapter_dpo` with `adapter_sft` NLI safety fallback).",
            "   - Already-cohesive long investigative essay sections (*America Tried to Contain China's AI*, *Ten Agents* `s04`, *Integrating AI Evals* `s07`) split into ~`220`-word paragraph groups where clean paragraphs pass untouched and localized warn/punctuation/`-ing` tells are cleaned surgically across `adapter_sft` + `adapter_dpo`.",
            f"3. **Paragraph-Window Bidirectional `DeBERTa-v3` NLI + Numeric/Acronym Anchor Validation:** Cut blind `factual_loss` verdicts vs. Original from **`{v1_floss}/18` (`v1`) -> `{v11_floss}/18` (`v1.1`)**, while moving blind preference vs. Original from **`{v1_wo_str}` -> `{v11_wo_str}`** and vs. Untuned `gemma-4-E4B-it` from **`{v1_wu_str}` -> `{v11_wu_str}`**.",
            "",
            "## 3. Section-by-Section `v1` vs. `v1.1` Unblinded Audit (`n=18`)",
            "",
            "| Section ID | Route (`v1.1`) | Tells (`-ing`): Orig -> `v1` -> **`v1.1`** | `v1` Blind vs Orig (`Contract`) | **`v1.1` Blind vs Orig (`Contract`)** | **`v1.1` Blind vs Untuned `-it`** |",
            "|---|---|---:|---|---|---|",
        ]
    )
    for c in sec_cards:
        jo1 = c["v1_blind_vs_orig"] or {}
        jo11 = c["v11_blind_vs_orig"] or {}
        ju11 = c["v11_blind_vs_untuned"] or {}
        t_str = (
            f"`{c['orig_tells']}({c['orig_ing']})` -> "
            f"`{c['v1']['diag']['deslopper_total']}({c['v1']['diag']['trailing_ing_count']})` -> "
            f"**`{c['v11']['diag']['deslopper_total']}({c['v11']['diag']['trailing_ing_count']})`**"
        )
        v1_s = f"{jo1.get('winner','?')} ({jo1.get('strength','')}, `{jo1.get('meaning_equivalence','?')}`)"
        v11_s = f"**{jo11.get('winner','?')}** ({jo11.get('strength','')}, `{jo11.get('meaning_equivalence','?')}`)"
        u11_s = f"**{ju11.get('winner','?')}** ({ju11.get('strength','')})"
        md.append(f"| `{c['id']}` | `{c['v11_route']}` | {t_str} | {v1_s} | {v11_s} | {u11_s} |")

    (OUT_DIR / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote updated {OUT_DIR / 'RESULTS.md'} and {OUT_DIR / 'review.html'}")


if __name__ == "__main__":
    main()
