"""Join Blind Gemini Judge verdicts with local RTX 4080 detector scores and build RESULTS.md + review.html."""

from __future__ import annotations

import json
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
RUN_DIR = ROOT / "runs/deslopper-pilot-1227"
OUT_DIR = STUDY / "results/deslopper-pilot-1227"


def unblind_verdict(v: dict, key_entry: dict) -> dict:
    cand_side = key_entry["cand_side"]  # "A" or "B"
    pref = v.get("preference", "")
    reg = v.get("register_check", "")

    if cand_side == "A":
        cand_dumbed = reg in ("A_dumbed_down", "both_elementary")
        orig_dumbed = reg in ("B_dumbed_down", "both_elementary")
        if pref in ("strongly_prefer_A", "slightly_prefer_A"):
            rel_pref = "prefer_revision"
            strength = "strong" if "strongly" in pref else "slight"
        elif pref in ("strongly_prefer_B", "slightly_prefer_B"):
            rel_pref = "prefer_original"
            strength = "strong" if "strongly" in pref else "slight"
        else:
            rel_pref = pref
            strength = "tie"
    else:
        cand_dumbed = reg in ("B_dumbed_down", "both_elementary")
        orig_dumbed = reg in ("A_dumbed_down", "both_elementary")
        if pref in ("strongly_prefer_B", "slightly_prefer_B"):
            rel_pref = "prefer_revision"
            strength = "strong" if "strongly" in pref else "slight"
        elif pref in ("strongly_prefer_A", "slightly_prefer_A"):
            rel_pref = "prefer_original"
            strength = "strong" if "strongly" in pref else "slight"
        else:
            rel_pref = pref
            strength = "tie"

    meaning_eq = v.get("meaning_equivalence", "unknown")
    craft_pass = (
        meaning_eq == "intact"
        and not cand_dumbed
        and rel_pref in ("prefer_revision", "tie_high_craft")
    )
    return {
        "pair_id": v["pair_id"],
        "meaning_equivalence": meaning_eq,
        "register_raw": reg,
        "cand_dumbed_down": cand_dumbed,
        "orig_dumbed_down": orig_dumbed,
        "preference_raw": pref,
        "relative_preference": rel_pref,
        "preference_strength": strength,
        "blind_craft_and_fidelity_pass": craft_pass,
        "notes": v.get("notes", ""),
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gadsby | Deslopper + Gemini High-Craft 15-Passage Pilot</title>
<style>
  :root {
    --bg: #f4f5f2;
    --card: #ffffff;
    --ink: #182628;
    --muted: #526568;
    --line: #d4ddd8;
    --accent: #165b52;
    --accent-soft: #e6f2ef;
    --good: #156d3b;
    --good-bg: #e7f6ec;
    --warn: #8a5600;
    --warn-bg: #fef4e2;
    --bad: #9e2620;
    --bad-bg: #fce9e8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font: 15.5px/1.58 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-variant-numeric: tabular-nums;
  }
  main { max-width: 1460px; margin: 0 auto; padding: 28px 24px 64px; }
  h1 { font: 600 clamp(24px, 2.6vw, 36px)/1.22 Georgia, serif; margin: 0 0 8px; }
  h2 { font: 600 20px/1.3 Georgia, serif; margin: 22px 0 10px; }
  h3 { font: 600 15px/1.35 system-ui, sans-serif; margin: 0 0 8px; color: var(--accent); }
  p { margin: 0 0 10px; }
  .lead { color: var(--muted); max-width: 960px; margin-bottom: 18px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 18px 0; }
  .tabs button, .filter-bar button, .filter-bar select {
    border: 1px solid var(--line);
    background: var(--card);
    color: var(--ink);
    padding: 8px 14px;
    border-radius: 7px;
    font: 600 14px/1.2 system-ui, sans-serif;
    cursor: pointer;
  }
  .tabs button.active {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }
  .summary-box {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    overflow-x: auto;
    margin-bottom: 18px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { padding: 9px 13px; border-bottom: 1px solid #e6ece8; text-align: right; white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; font-weight: 600; }
  thead th { background: #eaf0ed; color: var(--accent); }
  tbody tr:last-child td { border-bottom: 0; }
  .filter-bar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    margin-bottom: 16px; padding: 10px 14px; background: var(--card);
    border: 1px solid var(--line); border-radius: 9px;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    margin-bottom: 18px;
    overflow: hidden;
  }
  .card-head {
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
    padding: 12px 18px; background: #eef3f0; border-bottom: 1px solid var(--line);
    font-size: 14px;
  }
  .cols {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
  }
  .col {
    padding: 16px 18px;
    border-right: 1px solid var(--line);
  }
  .col:last-child { border-right: 0; }
  .prose {
    font: 16px/1.64 Georgia, serif;
    color: #152022;
    margin: 10px 0 12px;
  }
  .pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font: 600 12px/1.4 system-ui, sans-serif;
    margin: 2px 4px 2px 0;
  }
  .pill.good { background: var(--good-bg); color: var(--good); }
  .pill.warn { background: var(--warn-bg); color: var(--warn); }
  .pill.bad { background: var(--bad-bg); color: var(--bad); }
  .pill.neutral { background: #edf1ef; color: #36494c; }
  .meta { font-size: 13px; color: var(--muted); border-top: 1px dashed var(--line); padding-top: 8px; margin-top: 8px; }
  .judge-note {
    background: #f8faf9; border-left: 3px solid var(--accent);
    padding: 8px 11px; margin-top: 8px; font-size: 13.2px; color: #26393b;
  }
  .hidden { display: none !important; }
</style>
</head>
<body>
<main>
  <h1>Deslopper + Gemini High-Craft 15-Passage Pilot</h1>
  <p class="lead">
    Testing (1) whether open AI detectors falsely flag verified pre-2021 high-craft human prose, and
    (2) whether reference-grounded + deterministic-tell-guided Gemini revisions flip Ouroboros 1.7B,
    Smaug E4B, and Open Pangram RoBERTa <strong>without dumbing down adult prose</strong>.
  </p>

  <div class="summary-box" id="summary-tables"></div>

  <div class="tabs">
    <button id="tab-pilot" class="active" onclick="setTab('pilot')">1. 15 Pilot Revisions (Original vs Surgical vs Editorial)</button>
    <button id="tab-h2" onclick="setTab('h2')">2. Pre-2021 Published Human Baseline (H2, n=15)</button>
    <button id="tab-h1" onclick="setTab('h1')">3. High-Craft EditLens Human Baseline (H1, n=15)</button>
  </div>

  <div class="filter-bar" id="pilot-controls">
    <label>Genre:
      <select id="genre-filter" onchange="render()">
        <option value="all">All 5 genres (15)</option>
        <option value="amazon_reviews">amazon_reviews (3)</option>
        <option value="google_reviews">google_reviews (3)</option>
        <option value="news">news (3)</option>
        <option value="fineweb_edu">fineweb_edu (3)</option>
        <option value="reddit_writing_prompts">reddit_writing_prompts (3)</option>
      </select>
    </label>
    <button id="toggle-v2" onclick="toggleV2()">Show Old Dumbed-Down sft17b_v2: OFF</button>
  </div>

  <div id="view-pilot"></div>
  <div id="view-h2" class="hidden"></div>
  <div id="view-h1" class="hidden"></div>
</main>
<script>
const DATA = __PAYLOAD__;
let currentTab = 'pilot';
let showV2 = false;

function esc(s) {
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function detBadge(name, d) {
  if (!d) return '';
  const cls = d.label === 'Human' ? 'good' : (d.label === 'Mixed' ? 'warn' : 'bad');
  const pct = (d.score * 100).toFixed(1) + '%';
  return `<span class="pill ${cls}">${esc(name)}: ${esc(d.label)} (${pct} AI)</span>`;
}

function renderSummary() {
  const s = DATA.summary;
  const rows = [
    ['Pre-2021 Published Human (H2, out-of-sample)', s.cohorts.H2_pre2021_published_human, '—', '—'],
    ['EditLens High-Craft Human (H1)', s.cohorts.H1_editlens_highcraft_human, '—', '—'],
    ['Pilot 15 AI Originals', s.cohorts.pilot15_ai_originals, '—', '—'],
  ];
  if (s.arms.sft17b_v2) {
    const a = s.arms.sft17b_v2;
    rows.push(['Old sft17b_v2 (poisoned baseline)', a, `${a.craft_guardrail_pass}/${a.n}`, `${a.median_word_edit_pct}%`]);
  }
  for (const [key, label] of [['surgical', 'Deslopper Surgical (Gemini 1-shot)'], ['editorial', 'Deslopper Editorial (Gemini 5-pass 1-shot)'], ['best2_highcraft', 'Best-of-2 High-Craft (Smaug+RoBERTa -> Held-out Ouro)']]) {
    if (s.arms[key]) {
      const a = s.arms[key];
      const blindStr = a.blind_craft_pass !== undefined ? `${a.blind_craft_pass}/${a.n} blind-ok (${a.craft_guardrail_pass}/${a.n} floor)` : `${a.craft_guardrail_pass}/${a.n}`;
      rows.push([label, a, blindStr, `${a.median_word_edit_pct}%`]);
    }
  }
  let html = `<table><thead><tr>
    <th>Cohort / Arm</th>
    <th>Ouroboros Hum (mean AI)</th>
    <th>Smaug Hum (mean AI)</th>
    <th>RoBERTa Hum (mean AI)</th>
    <th>3-of-3 Human</th>
    <th>Craft &amp; Fidelity Gate</th>
    <th>Verified Clean + Ouro Hum</th>
    <th>Verified Clean + 3-of-3 Hum</th>
    <th>Med Edit %</th>
    <th>Tells / -ing</th>
    <th>WordLen / &ge;8ch%</th>
  </tr></thead><tbody>`;
  for (const [label, c, craftStr, editStr] of rows) {
    if (!c || !c.n) continue;
    const st = c.stylometry;
    const jo = c.joint_verified_ouro_human !== undefined ? `<strong>${c.joint_verified_ouro_human}/${c.n}</strong>` : '—';
    const j3 = c.joint_verified_3of3_human !== undefined ? `<strong>${c.joint_verified_3of3_human}/${c.n}</strong>` : '—';
    html += `<tr>
      <td>${esc(label)}</td>
      <td><strong>${c.ouroboros.human}/${c.n}</strong> (${c.ouroboros.mean_ai_pct}%)</td>
      <td><strong>${c.smaug.human}/${c.n}</strong> (${c.smaug.mean_ai_pct}%)</td>
      <td><strong>${c.roberta.human}/${c.n}</strong> (${c.roberta.mean_ai_pct}%)</td>
      <td><strong>${c.unanimous_3of3_human}/${c.n}</strong></td>
      <td>${esc(craftStr)}</td>
      <td>${jo}</td>
      <td>${j3}</td>
      <td>${esc(editStr)}</td>
      <td>${st.mean_tells} / ${st.mean_trailing_ing}</td>
      <td>${st.mean_word_len} / ${st.mean_complex_8ch_pct}%</td>
    </tr>`;
  }
  html += `</tbody></table>`;
  document.getElementById('summary-tables').innerHTML = html;
}

function setTab(t) {
  currentTab = t;
  for (const id of ['pilot', 'h2', 'h1']) {
    document.getElementById('tab-' + id).classList.toggle('active', id === t);
    document.getElementById('view-' + id).classList.toggle('hidden', id !== t);
  }
  document.getElementById('pilot-controls').classList.toggle('hidden', t !== 'pilot');
}

function toggleV2() {
  showV2 = !showV2;
  document.getElementById('toggle-v2').textContent = `Show Old Dumbed-Down sft17b_v2: ${showV2 ? 'ON' : 'OFF'}`;
  renderPilot();
}

function renderArmCol(title, arm) {
  if (!arm) return '';
  const d = arm.diagnostics;
  const det = arm.detectors;
  const bj = arm.blind_judge;
  let judgeHtml = '';
  if (bj) {
    const pCls = bj.blind_craft_and_fidelity_pass ? 'good' : 'bad';
    judgeHtml = `<div class="judge-note">
      <span class="pill ${pCls}">Blind Gemini: ${esc(bj.relative_preference)} (${esc(bj.preference_strength)})</span>
      <span class="pill ${bj.meaning_equivalence === 'intact' ? 'good' : 'bad'}">Meaning: ${esc(bj.meaning_equivalence)}</span>
      <span class="pill ${bj.cand_dumbed_down ? 'bad' : 'good'}">${bj.cand_dumbed_down ? 'DUMBED DOWN' : 'Adult Register'}</span>
      <div style="margin-top:4px">${esc(bj.notes)}</div>
    </div>`;
  }
  return `<div class="col">
    <h3>${esc(title)} <span class="pill neutral">edit ${arm.word_edit_pct}%</span>
      <span class="pill ${arm.craft_guardrail_pass ? 'good' : 'bad'}">${arm.craft_guardrail_pass ? 'Floor OK' : 'Floor FAIL: ' + arm.craft_guardrail_reasons.join(', ')}</span>
    </h3>
    <div>
      ${detBadge('Ouroboros', det.ouroboros)}
      ${detBadge('Smaug', det.smaug)}
      ${detBadge('RoBERTa', det.roberta)}
      ${detBadge('Desklib', det.desklib)}
    </div>
    <div class="prose">${esc(arm.text)}</div>
    <div class="meta">
      tells=${d.deslopper_total} | -ing=${d.trailing_ing_count} | wlen=${d.avg_word_len} | &ge;8ch=${d.pct_complex_8ch}% | MATTR=${d.mattr40} | rhythmCV=${d.rhythm_cv} | NLI_min=${arm.nli?.min ?? '—'}
    </div>
    ${judgeHtml}
  </div>`;
}

function renderPilot() {
  const gf = document.getElementById('genre-filter').value;
  const recs = DATA.pilot_records.filter(r => gf === 'all' || r.source === gf);
  let html = '';
  for (const r of recs) {
    const od = r.orig_diagnostics;
    const tellsList = od.deslopper_hits.map(h => `${h.name}(${JSON.stringify(h.matched)})`).join(', ') || 'none';
    const ingsList = od.trailing_ing_examples.join('; ') || 'none';
    html += `<div class="card">
      <div class="card-head">
        <div><strong>${esc(r.id)}</strong> &middot; <span>${esc(r.source)}</span> &middot; <span style="color:var(--muted)">generator: ${esc(r.generator)}</span></div>
        <div>Original tells: <code>${esc(tellsList)}</code> | -ing: <code>${esc(ingsList)}</code></div>
      </div>
      <div class="cols">
        <div class="col">
          <h3>Original AI Draft</h3>
          <div>
            ${detBadge('Ouroboros', r.orig_detectors.ouroboros)}
            ${detBadge('Smaug', r.orig_detectors.smaug)}
            ${detBadge('RoBERTa', r.orig_detectors.roberta)}
            ${detBadge('Desklib', r.orig_detectors.desklib)}
          </div>
          <div class="prose">${esc(r.orig_text)}</div>
          <div class="meta">
            tells=${od.deslopper_total} | -ing=${od.trailing_ing_count} | wlen=${od.avg_word_len} | &ge;8ch=${od.pct_complex_8ch}% | MATTR=${od.mattr40} | rhythmCV=${od.rhythm_cv}
          </div>
        </div>
        ${renderArmCol('Deslopper Surgical (Targeted High-Craft)', r.arms.surgical)}
        ${renderArmCol('Deslopper Editorial (5-Pass Coarse-to-Fine)', r.arms.editorial)}
        ${showV2 ? renderArmCol('Old sft17b_v2 (Dumbed-Down Baseline)', r.arms.sft17b_v2) : ''}
      </div>
    </div>`;
  }
  document.getElementById('view-pilot').innerHTML = html;
}

function renderHuman(key, elId) {
  const rows = DATA.human_records[key] || [];
  let html = '';
  for (const r of rows) {
    const d = r.diagnostics;
    html += `<div class="card">
      <div class="card-head">
        <div><strong>${esc(r.id)}</strong> &middot; <span>${esc(r.source)}</span></div>
        <div style="color:var(--muted)">${esc(r.provenance)}</div>
      </div>
      <div class="col">
        <div>
          ${detBadge('Ouroboros', r.detectors.ouroboros)}
          ${detBadge('Smaug', r.detectors.smaug)}
          ${detBadge('RoBERTa', r.detectors.roberta)}
          ${detBadge('Desklib', r.detectors.desklib)}
        </div>
        <div class="prose">${esc(r.text)}</div>
        <div class="meta">
          words=${r.words} | tells=${d.deslopper_total} | -ing=${d.trailing_ing_count} | wlen=${d.avg_word_len} | &ge;8ch=${d.pct_complex_8ch}% | MATTR=${d.mattr40} | rhythmCV=${d.rhythm_cv}
        </div>
      </div>
    </div>`;
  }
  document.getElementById(elId).innerHTML = html;
}

function render() {
  renderSummary();
  renderPilot();
  renderHuman('H2_pre2021_published', 'view-h2');
  renderHuman('H1_editlens_highcraft', 'view-h1');
}
render();
</script>
</body>
</html>
"""


def main():
    scored = json.loads((OUT_DIR / "scored_pilot.json").read_text(encoding="utf-8"))
    blind_key = json.loads((RUN_DIR / "blind_key_1227.json").read_text(encoding="utf-8"))
    verdicts_raw = [
        json.loads(line)
        for line in (RUN_DIR / "blind_verdicts_1227.jsonl").open(encoding="utf-8")
        if line.strip()
    ]

    unblinded_by_id_arm = {}
    control_results = []
    for v in verdicts_raw:
        pid_pair = v["pair_id"]
        ke = blind_key[pid_pair]
        ub = unblind_verdict(v, ke)
        ub["id"] = ke["id"]
        ub["source"] = ke["source"]
        ub["arm"] = ke["arm"]
        if ke["arm"] == "sft17b_v2_control":
            control_results.append(ub)
            unblinded_by_id_arm[(ke["id"], "sft17b_v2")] = ub
        else:
            unblinded_by_id_arm[(ke["id"], ke["arm"])] = ub

    # Attach blind judge verdicts to pilot_records and compute verified joint metrics
    best2_rows = []
    for rec in scored["pilot_records"]:
        pid = rec["id"]
        for arm_name, arm_obj in rec["arms"].items():
            bj = unblinded_by_id_arm.get((pid, arm_name))
            if bj:
                arm_obj["blind_judge"] = bj
            arm_obj["full_verified_clean"] = bool(
                arm_obj["hygiene_pass"]
                and arm_obj["craft_guardrail_pass"]
                and arm_obj["nli"].get("min", 0.0) >= 0.50
                and (bj["blind_craft_and_fidelity_pass"] if bj else False)
            )

        # Best-of-2 High-Craft selection: choose between surgical & editorial ONLY among
        # candidates passing full_verified_clean, ranked by (Smaug + RoBERTa) mean AI score
        # (keeping Ouroboros 100% held-out!)
        cands = [
            (an, rec["arms"][an])
            for an in ("surgical", "editorial")
            if an in rec["arms"] and rec["arms"][an]["full_verified_clean"]
        ]
        if not cands:
            # Fallback to whichever arm has better blind judge / craft if neither passed all gates
            cands = [(an, rec["arms"][an]) for an in ("surgical", "editorial") if an in rec["arms"]]
        cands.sort(key=lambda item: (
            0 if item[1]["full_verified_clean"] else 1,
            item[1]["detectors"]["smaug"]["score"] + item[1]["detectors"]["roberta"]["score"],
        ))
        chosen_name, chosen = cands[0]
        best2_rows.append({"chosen_arm": chosen_name, **chosen})

    # Update arm summaries with blind-judge and joint-verified counts
    for arm_name in ("sft17b_v2", "surgical", "editorial"):
        if arm_name not in scored["summary"]["arms"]:
            continue
        arows = [r["arms"][arm_name] for r in scored["pilot_records"] if arm_name in r["arms"]]
        s_arm = scored["summary"]["arms"][arm_name]
        judged = [x for x in arows if "blind_judge" in x]
        if arm_name != "sft17b_v2":
            s_arm["blind_meaning_intact"] = sum(1 for x in judged if x["blind_judge"]["meaning_equivalence"] == "intact")
            s_arm["blind_adult_register"] = sum(1 for x in judged if not x["blind_judge"]["cand_dumbed_down"])
            s_arm["blind_prefer_or_tie_highcraft"] = sum(
                1 for x in judged if x["blind_judge"]["relative_preference"] in ("prefer_revision", "tie_high_craft")
            )
            s_arm["blind_prefer_revision"] = sum(
                1 for x in judged if x["blind_judge"]["relative_preference"] == "prefer_revision"
            )
            s_arm["blind_craft_pass"] = sum(1 for x in arows if x["full_verified_clean"])
            s_arm["joint_verified_ouro_human"] = sum(
                1 for x in arows if x["full_verified_clean"] and x["detectors"]["ouroboros"]["label"] == "Human"
            )
            s_arm["joint_verified_3of3_human"] = sum(
                1
                for x in arows
                if x["full_verified_clean"]
                and all(x["detectors"][d]["label"] == "Human" for d in ("ouroboros", "smaug", "roberta"))
            )
        else:
            s_arm["joint_verified_ouro_human"] = 0
            s_arm["joint_verified_3of3_human"] = 0

    # Add best2_highcraft summary
    n_b2 = len(best2_rows)
    b2_sum = {"n": n_b2}
    for det in ("ouroboros", "smaug", "roberta", "desklib"):
        b2_sum[det] = {
            "human": sum(1 for x in best2_rows if x["detectors"][det]["label"] == "Human"),
            "mixed": sum(1 for x in best2_rows if x["detectors"][det]["label"] == "Mixed"),
            "ai": sum(1 for x in best2_rows if x["detectors"][det]["label"] == "AI"),
            "mean_ai_pct": round(100.0 * sum(x["detectors"][det]["score"] for x in best2_rows) / n_b2, 2),
        }
    b2_sum["unanimous_3of3_human"] = sum(
        1 for x in best2_rows if all(x["detectors"][d]["label"] == "Human" for d in ("ouroboros", "smaug", "roberta"))
    )
    b2_sum["craft_guardrail_pass"] = sum(1 for x in best2_rows if x["craft_guardrail_pass"])
    b2_sum["blind_craft_pass"] = sum(1 for x in best2_rows if x["full_verified_clean"])
    b2_sum["joint_verified_ouro_human"] = sum(
        1 for x in best2_rows if x["full_verified_clean"] and x["detectors"]["ouroboros"]["label"] == "Human"
    )
    b2_sum["joint_verified_3of3_human"] = sum(
        1
        for x in best2_rows
        if x["full_verified_clean"]
        and all(x["detectors"][d]["label"] == "Human" for d in ("ouroboros", "smaug", "roberta"))
    )
    b2_sum["median_word_edit_pct"] = sorted(x["word_edit_pct"] for x in best2_rows)[n_b2 // 2]
    b2_diags = [x["diagnostics"] for x in best2_rows]
    b2_sum["stylometry"] = {
        "mean_tells": round(sum(d["deslopper_total"] for d in b2_diags) / n_b2, 2),
        "mean_trailing_ing": round(sum(d["trailing_ing_count"] for d in b2_diags) / n_b2, 2),
        "mean_word_len": round(sum(d["avg_word_len"] for d in b2_diags) / n_b2, 2),
        "mean_complex_8ch_pct": round(sum(d["pct_complex_8ch"] for d in b2_diags) / n_b2, 2),
        "mean_mattr40": round(sum(d["mattr40"] for d in b2_diags) / n_b2, 3),
        "mean_rhythm_cv": round(sum(d["rhythm_cv"] for d in b2_diags) / n_b2, 3),
        "mean_opening_div": round(sum(d["opening_diversity"] for d in b2_diags) / n_b2, 3),
    }
    scored["summary"]["arms"]["best2_highcraft"] = b2_sum
    scored["summary"]["blind_judge_v2_controls"] = {
        "n": len(control_results),
        "flagged_dumbed_down": sum(1 for c in control_results if c["cand_dumbed_down"]),
        "preferred_original": sum(1 for c in control_results if c["relative_preference"] == "prefer_original"),
        "passed_craft_gate": sum(1 for c in control_results if c["blind_craft_and_fidelity_pass"]),
        "details": control_results,
    }

    (OUT_DIR / "scored_pilot.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")

    # Build HTML viewer
    html_str = HTML_TEMPLATE.replace("__PAYLOAD__", json.dumps(scored))
    (OUT_DIR / "review.html").write_text(html_str, encoding="utf-8")

    # Build concise markdown report RESULTS.md
    s = scored["summary"]
    h2s = s["cohorts"]["H2_pre2021_published_human"]
    h1s = s["cohorts"]["H1_editlens_highcraft_human"]
    ais = s["cohorts"]["pilot15_ai_originals"]
    ctrl = s["blind_judge_v2_controls"]

    md = [
        "# Deslopper + Gemini High-Craft 15-Passage Pilot (Dec 27, 2026)",
        "",
        "## 1. Do Open Detectors Falsely Flag Well-Written Pre-2023 Human Prose?",
        "",
        "| Cohort (n=15 each, 3/genre) | Ouroboros 1.7B Human (mean AI%) | Smaug E4B Human (mean AI%) | Open Pangram RoBERTa Human (mean AI%) | Desklib Human (mean AI%) | Unanimous 3-of-3 Human | Mean Tells / `-ing` | WordLen / `>=8ch%` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, c in (
        ("**H2: Pre-2021 Published Human** *(out-of-sample 2003-2019)*", h2s),
        ("**H1: EditLens High-Craft Human** *(high-register adult)*", h1s),
        ("**Pilot 15 Frozen AI Originals**", ais),
    ):
        st = c["stylometry"]
        md.append(
            f"| {label} | **{c['ouroboros']['human']}/{c['n']}** ({c['ouroboros']['mean_ai_pct']}%) | "
            f"**{c['smaug']['human']}/{c['n']}** ({c['smaug']['mean_ai_pct']}%) | "
            f"**{c['roberta']['human']}/{c['n']}** ({c['roberta']['mean_ai_pct']}%) | "
            f"**{c['desklib']['human']}/{c['n']}** ({c['desklib']['mean_ai_pct']}%) | "
            f"**{c['unanimous_3of3_human']}/{c['n']}** | "
            f"{st['mean_tells']} / {st['mean_trailing_ing']} | "
            f"{st['mean_word_len']} / {st['mean_complex_8ch_pct']}% |"
        )

    md.extend([
        "",
        "## 2. Blind Gemini Critic Calibration & High-Craft Deslopping Audit",
        "",
        f"- **Calibration on 5 blinded `sft17b_v2` controls** (mixed randomly into the 35 shuffled A/B pairs): "
        f"the Blind Gemini Critic flagged **`{ctrl['flagged_dumbed_down']}/{ctrl['n']}`** as dumbed-down, "
        f"preferred the original AI draft on **`{ctrl['preferred_original']}/{ctrl['n']}`**, and passed **`{ctrl['passed_craft_gate']}/{ctrl['n']}`**.",
        "",
        "| Arm (15 frozen passages) | Med Edit % | Craft Floor Pass | Blind Meaning Intact | Blind Adult Register | Blind Prose >= Orig (Prefer Rev) | **Full Verified Clean** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    if "sft17b_v2" in s["arms"]:
        a = s["arms"]["sft17b_v2"]
        md.append(
            f"| `sft17b_v2` *(old poisoned distillation)* | {a['median_word_edit_pct']}% | **{a['craft_guardrail_pass']}/{a['n']}** | — | {ctrl['n'] - ctrl['flagged_dumbed_down']}/{ctrl['n']} *(ctrl)* | {ctrl['passed_craft_gate']}/{ctrl['n']} *(ctrl)* | **0/{a['n']}** |"
        )
    for key, label in (("surgical", "`Deslopper Surgical` *(1-shot Gemini)*"), ("editorial", "`Deslopper Editorial` *(5-pass 1-shot Gemini)*")):
        a = s["arms"][key]
        md.append(
            f"| {label} | {a['median_word_edit_pct']}% | **{a['craft_guardrail_pass']}/{a['n']}** | "
            f"**{a['blind_meaning_intact']}/{a['n']}** | **{a['blind_adult_register']}/{a['n']}** | "
            f"**{a['blind_prefer_or_tie_highcraft']}/{a['n']}** ({a['blind_prefer_revision']} prefer rev) | "
            f"**{a['blind_craft_pass']}/{a['n']}** |"
        )

    md.extend([
        "",
        "## 3. Detector Transfer Without Dumbing Down (Held-Out Ouroboros + Smaug + RoBERTa)",
        "",
        "| Arm | Ouroboros Human (mean AI%) | Smaug Human (mean AI%) | RoBERTa Human (mean AI%) | Raw 3-of-3 Human | **Verified Clean + Ouro Human** | **Verified Clean + 3-of-3 Human** | WordLen / `>=8ch%` | Tells / `-ing` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, label in (
        ("orig", "Pilot 15 AI Originals"),
        ("sft17b_v2", "`sft17b_v2` *(dumbed-down baseline)*"),
        ("surgical", "`Deslopper Surgical` *(zero detector peeking)*"),
        ("editorial", "`Deslopper Editorial` *(zero detector peeking)*"),
        ("best2_highcraft", "`Best-of-2 High-Craft` *(Smaug+RoBERTa -> Held-out Ouro)*"),
    ):
        if key == "orig":
            c = ais
            jo = j3 = "—"
        else:
            if key not in s["arms"]:
                continue
            c = s["arms"][key]
            jo = f"**{c['joint_verified_ouro_human']}/{c['n']}**"
            j3 = f"**{c['joint_verified_3of3_human']}/{c['n']}**"
        st = c["stylometry"]
        md.append(
            f"| {label} | **{c['ouroboros']['human']}/{c['n']}** ({c['ouroboros']['mean_ai_pct']}%) | "
            f"**{c['smaug']['human']}/{c['n']}** ({c['smaug']['mean_ai_pct']}%) | "
            f"**{c['roberta']['human']}/{c['n']}** ({c['roberta']['mean_ai_pct']}%) | "
            f"**{c['unanimous_3of3_human']}/{c['n']}** | {jo} | {j3} | "
            f"{st['mean_word_len']} / {st['mean_complex_8ch_pct']}% | {st['mean_tells']} / {st['mean_trailing_ing']} |"
        )

    (OUT_DIR / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'RESULTS.md'} and {OUT_DIR / 'review.html'}")


if __name__ == "__main__":
    main()
