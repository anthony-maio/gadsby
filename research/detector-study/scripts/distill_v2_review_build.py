"""Build sft_v2_cases.jsonl and a self-contained blind human review page (review.html)
for sft17b_v2 on the 60 frozen held-out passages (both best-of-8 and single-shot greedy).

Scores all unique sft17b_v2 held-out candidates + originals on local RTX 4080
(Ouroboros 1.7B, Open Pangram RoBERTa, Desklib v1.01, Smaug E4B, two-way DeBERTa-v3 NLI)
to reproduce exact best-of-8 selection and embed unblinded metadata behind a blind toggle.
"""

import gc
import hashlib
import importlib
import json
import os
import random
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

import prose_hygiene

HELDOUT_PATH = ROOT / "runs/frontier-1219/inputs.jsonl"
GENS_PATH = ROOT / "runs/distill-v2-1224/heldout_gens_v2.jsonl"
OUT_DIR = STUDY / "results/distill-v2-1224"

SMAUG_REPO = "abacusai/Smaug-AI-Text-Detector-E4B"
SMAUG_REV = "b8060e1fef0bf5241991cd0a4dccdfd3a4820dd9"
OURO_REPO = "Jour/ouroboros-detector"
OURO_REV = "04e03a11d40d4d330a66162158f42ce217c5f4ce"
ROBERTA_REPO = "pangram/editlens_roberta-large"
ROBERTA_REV = "f93e1ace74528cfb48f337ab2fe946fb71a728cb"
DESKLIB_REPO = "desklib/ai-text-detector-v1.01"
DESKLIB_REV = "5fdea974cd4287c61674951ec78803aa274e2fb7"
NLI_REPO = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_REV = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def snap_path(repo: str, rev: str) -> Path:
    p = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / rev
    )
    if not p.is_dir():
        raise FileNotFoundError(f"Missing local snapshot {p}")
    return p


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def score_detectors(unique: dict) -> dict:
    scores = {h: {} for h in unique}

    print(f"Scoring {len(unique)} texts with Ouroboros...", flush=True)
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    ouro_src = Path.home() / ".cache/gadsby-probes/ouroboros-9088b72/src"
    if ouro_src.is_dir() and str(ouro_src) not in sys.path:
        sys.path.insert(0, str(ouro_src))
    from ouroboros.infer.predict import Predictor

    om = Predictor.from_pretrained(snap_path(OURO_REPO, OURO_REV), device="cuda")
    for h, t in unique.items():
        r = om.predict(t)
        scores[h]["ouroboros"] = {
            "label": {"human": "Human", "mixed": "Mixed", "ai": "AI"}[r.document_label],
            "score": round(float(r.weighted_ai_fraction) * 100.0, 2),
        }
    del om
    free_gpu()

    print(f"Scoring {len(unique)} texts with Open Pangram RoBERTa...", flush=True)
    rp = snap_path(ROBERTA_REPO, ROBERTA_REV)
    rtok = AutoTokenizer.from_pretrained(rp, local_files_only=True)
    rclf = AutoModelForSequenceClassification.from_pretrained(rp, local_files_only=True).cuda().eval()
    items = list(unique.items())
    for i in range(0, len(items), 16):
        b = items[i : i + 16]
        enc = rtok([t for _, t in b], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        probs = rclf(**enc).logits.float().softmax(dim=-1)
        bks = probs.argmax(dim=-1).cpu().tolist()
        scs = ((probs * torch.arange(4, device=probs.device)).sum(dim=-1) / 3.0).cpu().tolist()
        for (h, _), bk, sc in zip(b, bks, scs):
            scores[h]["roberta"] = {"label": ("Human", "Mixed", "Mixed", "AI")[bk], "score": round(float(sc) * 100.0, 2)}
    del rclf
    free_gpu()

    print(f"Scoring {len(unique)} texts with Desklib...", flush=True)
    from safetensors.torch import load_file
    from transformers import AutoConfig

    dp = snap_path(DESKLIB_REPO, DESKLIB_REV)
    dtok = AutoTokenizer.from_pretrained(dp, local_files_only=True)
    w = load_file(dp / "model.safetensors")
    head = torch.nn.Linear(w["classifier.weight"].shape[1], 1)
    head.load_state_dict({k.removeprefix("classifier."): v for k, v in w.items() if k.startswith("classifier.")})
    head = head.cuda().eval()
    bb = AutoModel.from_config(AutoConfig.from_pretrained(dp, local_files_only=True))
    bb.load_state_dict({k.removeprefix("model."): v for k, v in w.items() if k.startswith("model.")}, strict=True)
    bb = bb.cuda().eval()
    for h, t in items:
        enc = dtok(t, return_tensors="pt", truncation=True, max_length=768).to("cuda")
        hid = bb(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1)
        sc = head((hid * m).sum(dim=1) / m.sum(dim=1)).sigmoid().item()
        scores[h]["desklib"] = {"label": "AI" if sc >= 0.5 else "Human", "score": round(float(sc) * 100.0, 2)}
    del bb, head
    free_gpu()

    print(f"Scoring {len(unique)} texts with Smaug E4B...", flush=True)
    sp = snap_path(SMAUG_REPO, SMAUG_REV)
    opts = {"local_files_only": True, "trust_remote_code": True}
    stok = AutoTokenizer.from_pretrained(sp, **opts)
    sm = AutoModel.from_pretrained(sp, dtype=torch.bfloat16, **opts).cuda().eval()
    module = type(sm).__module__
    scoring = importlib.import_module(module.rsplit(".", 1)[0] + ".scoring")
    hashes = list(unique.keys())
    texts = [scoring.norm_text(unique[h]) for h in hashes]
    f_lin = torch.linspace(0, 1, sm.config.num_share_buckets, device=sm.device)
    proj = torch.stack(
        [(1 - 2 * f_lin).clamp_min(0), (1 - 2 * (f_lin - 0.5).abs()).clamp_min(0), (2 * f_lin - 1).clamp_min(0)],
        dim=1,
    )
    encoded = stok(texts, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = [e[1:] for e in encoded["offset_mapping"]]
    cfg = sm.config
    preps = [None] * len(hashes)
    for size, group in groupby(sorted(range(len(hashes)), key=lambda i: len(ids[i])), key=lambda i: len(ids[i])):
        if size > cfg.window_tokens:
            for j in group:
                tp, pri, offsets[j] = sm._token_probs(texts[j], stok, 2)
                preps[j] = scoring.prepare({"probs": tp, "segp": np.broadcast_to(pri, tp.shape), "offsets": offsets[j]}, texts[j])
            continue
        indices = list(group)
        width = min(8, max(1, 4096 // (2 * size - 1)))
        pos = 0
        while pos < len(indices):
            chunk = indices[pos : pos + width]
            try:
                x_t = torch.tensor([ids[j] for j in chunk], dtype=torch.long, device=sm.device)
                seq = torch.cat([x_t, x_t[:, 1:]], dim=1)
                heads = sm(input_ids=seq, attention_mask=torch.ones_like(seq))
                tp_arr = torch.softmax(heads.token_logits[:, x_t.shape[1] :].float(), -1).cpu().numpy()
                sh = torch.softmax(heads.window_logits.float(), -1)
                pc = torch.cat([row @ proj for row in sh.split(1)])
                pr_arr = (pc / pc.sum(dim=1, keepdim=True)).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                width = max(1, len(chunk) // 2)
                continue
            for j, tp, pr in zip(chunk, tp_arr, pr_arr):
                preps[j] = scoring.prepare({"probs": tp, "segp": np.broadcast_to(pr, tp.shape), "offsets": offsets[j]}, texts[j])
            pos += len(chunk)
    order = sorted(range(len(hashes)), key=lambda i: len(offsets[i]))
    vmap = {"human": "Human", "mixed": "Mixed", "ai": "AI"}
    for i in range(0, len(order), 256):
        js = order[i : i + 256]
        decs = scoring.decode_prepared([preps[j] for j in js], cfg.scoring_params, with_marginals=True)
        for j, dec in zip(js, decs):
            marg = dec["marginals"].astype(np.float64)
            scores[hashes[j]]["smaug"] = {
                "label": vmap.get(dec["verdict"], dec["verdict"]),
                "score": round(float(marg[:, 1:].sum(1).mean()) * 100.0, 2),
            }
    del sm
    free_gpu()
    return scores


@torch.inference_mode()
def score_nli(pairs: list) -> dict:
    print(f"Scoring {len(pairs)} pairs with two-way NLI...", flush=True)
    p = snap_path(NLI_REPO, NLI_REV)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(p, local_files_only=True).cuda().eval()
    out = {}
    for i in range(0, len(pairs), 16):
        b = pairs[i : i + 16]
        ef = tok([a for _, _, a, _ in b], [c for _, _, _, c in b], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pf = clf(**ef).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        er = tok([c for _, _, _, c in b], [a for _, _, a, _ in b], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pr = clf(**er).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        for (pid, h, _, _), f_s, r_s in zip(b, pf, pr):
            out[(pid, h)] = round(min(f_s, r_s), 4)
    del clf
    free_gpu()
    return out


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Gadsby | Blind Human Review — sft17b_v2 (60 Frozen Held-Out Passages)</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f5f2;color:#172d31;font:15px/1.55 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;width:min(1440px,95%);padding:28px 0 60px}
header{max-width:960px;margin-bottom:18px}
small{letter-spacing:.09em;font-weight:700;color:#185952;text-transform:uppercase;font-size:12px}
h1{font:600 clamp(26px,3vw,38px)/1.2 Georgia,serif;margin:6px 0 10px}
header p{color:#314d4c;margin:0 0 10px}
.panel{border:1px solid #c7d5ce;border-radius:8px;background:#fff;padding:16px 20px;margin-bottom:16px}
.scoreboard{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px}
.stat{background:#f7faf8;border:1px solid #dce6e0;border-radius:6px;padding:10px 14px}
.stat .k{font-size:12px;color:#3f5c57;font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.stat .v{font-size:22px;font-weight:700;color:#172d31;margin-top:2px}
.stat .s{font-size:12px;color:#516d68}
.toolbar{position:sticky;top:0;z-index:10;background:#f3f5f2;padding:12px 0;border-bottom:1px solid #d5e0da;margin-bottom:18px}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
.group{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
select,button,input[type=text]{background:#fff;border:1px solid #93aba2;border-radius:6px;color:#172d31;font:500 14px system-ui;padding:7px 11px}
button{cursor:pointer}button:hover{background:#e5ede8}
button.primary{background:#194e49;color:#fff;border-color:#194e49}
button.primary:hover{background:#123b37}
button.active{background:#194e49;color:#fff;border-color:#194e49}
button.warn{border-color:#b56b3b;color:#8a451a;background:#fff8f3}
article{border:1px solid #c7d5ce;border-radius:8px;background:#fff;overflow:hidden;margin-bottom:22px}
.card-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;background:#194e49;color:#fff;padding:10px 18px}
.card-head h2{margin:0;font-size:15px;font-weight:600;display:flex;align-items:center;gap:10px}
.tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px;font-weight:600;background:rgba(255,255,255,.16);color:#fff}
.sides{display:grid;grid-template-columns:1fr 1fr}
.side{padding:18px 22px}
.side+.side{border-left:1px solid #d7e1dc}
.side-label{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px}
.side-label h3{margin:0;font-size:15px;color:#185952}
.passage{font:18px/1.6 Georgia,serif;color:#172d31;white-space:pre-wrap;margin:0}
.grade-bar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;padding:12px 20px;background:#f8faf9;border-top:1px solid #dce6e0}
.grade-group{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.grade-group span{font-size:13px;font-weight:600;color:#35534e;margin-right:4px}
.gbtn{padding:5px 11px;font-size:13px;border-radius:5px}
.gbtn.sel-good{background:#186b4f;color:#fff;border-color:#186b4f}
.gbtn.sel-mid{background:#9c6b1c;color:#fff;border-color:#9c6b1c}
.gbtn.sel-bad{background:#9b3526;color:#fff;border-color:#9b3526}
.gbtn.sel-pref{background:#194e49;color:#fff;border-color:#194e49}
.note-in{flex:1;min-width:200px;max-width:380px;padding:6px 10px;font-size:13px}
.reveal-box{padding:12px 20px;background:#f1f6f3;border-top:1px solid #cfe0d7;font-size:13.5px;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
.pill{display:inline-block;padding:2px 8px;border-radius:4px;font-size:12.5px;font-weight:600}
.p-hum{background:#dcf0e7;color:#0f5132}.p-mix{background:#fef0cc;color:#7a4f01}.p-ai{background:#fae5df;color:#893425}.p-neu{background:#e7eeeb;color:#314d4c}
.hidden{display:none!important}
@media(max-width:900px){.sides{grid-template-columns:1fr}.side+.side{border-left:0;border-top:1px solid #d7e1dc}}
</style>
</head>
<body>
<main>
<header>
  <small>Gadsby Detector Study &middot; Frozen Held-Out Blind Panel</small>
  <h1>Blind Human Review: <code>sft17b_v2</code> (60 Frozen Held-Out Passages)</h1>
  <p>Each card shows <strong>Passage A</strong> and <strong>Passage B</strong> in a deterministic randomized order (one is the AI original, one is the <code>Qwen3-1.7B-Base</code> LoRA rewrite). In <strong>Blind Mode</strong>, identities and detector scores stay hidden until you click <em>Reveal</em> or toggle Blind Mode off. Your grades auto-save to this browser and export cleanly to JSON or CSV.</p>
</header>

<div class="panel">
  <div class="scoreboard" id="scoreboard"></div>
</div>

<div class="toolbar">
  <div class="controls">
    <div class="group">
      <button id="btn-best8" class="active" onclick="setMode('best8')">Best-of-8 (Smaug+RoBERTa)</button>
      <button id="btn-greedy" onclick="setMode('greedy')">Single-Shot Greedy</button>
      <button id="btn-blind" class="primary" onclick="toggleBlind()">Blind Mode: ON</button>
    </div>
    <div class="group">
      <select id="f-genre" onchange="render()">
        <option value="all">All genres (60)</option>
        <option value="amazon_reviews">amazon_reviews</option>
        <option value="google_reviews">google_reviews</option>
        <option value="news">news</option>
        <option value="fineweb_edu">fineweb_edu</option>
        <option value="reddit_writing_prompts">reddit_writing_prompts</option>
      </select>
      <select id="f-status" onchange="render()">
        <option value="all">All grading states</option>
        <option value="ungraded">Ungraded only</option>
        <option value="graded">Graded only</option>
        <option value="ouro_hum">Held-out Ouroboros = Human (unblind)</option>
        <option value="all3_hum">3-of-3 Human (unblind)</option>
      </select>
      <input type="text" id="f-search" placeholder="Filter ID or text..." oninput="render()" style="width:165px">
    </div>
    <div class="group">
      <button onclick="exportData('json')">Export JSON</button>
      <button onclick="exportData('csv')">Export CSV</button>
      <button class="warn" onclick="clearGrades()">Reset Grades</button>
    </div>
  </div>
</div>

<div id="list"></div>
</main>

<script>
const DATA = __DATA_JSON__;
const STORE_KEY = "gadsby_sft17b_v2_blind_grades_v1";
let MODE = "best8";
let BLIND = true;
let REVEALED = {};
let GRADES = {};
try { GRADES = JSON.parse(localStorage.getItem(STORE_KEY) || "{}"); } catch(e) { GRADES = {}; }

function saveGrades(){ localStorage.setItem(STORE_KEY, JSON.stringify(GRADES)); }
function gKey(mode, id){ return mode + ":" + id; }

function setMode(m){
  MODE = m;
  document.getElementById("btn-best8").classList.toggle("active", m === "best8");
  document.getElementById("btn-greedy").classList.toggle("active", m === "greedy");
  render();
}

function toggleBlind(){
  BLIND = !BLIND;
  const b = document.getElementById("btn-blind");
  b.textContent = BLIND ? "Blind Mode: ON" : "Blind Mode: OFF (Revealed)";
  b.classList.toggle("primary", BLIND);
  render();
}

function toggleReveal(id){
  const k = gKey(MODE, id);
  REVEALED[k] = !REVEALED[k];
  render();
}

function setGrade(id, field, val){
  const k = gKey(MODE, id);
  if(!GRADES[k]) GRADES[k] = {};
  GRADES[k][field] = (GRADES[k][field] === val) ? null : val;
  saveGrades();
  render();
}

function setNote(id, val){
  const k = gKey(MODE, id);
  if(!GRADES[k]) GRADES[k] = {};
  GRADES[k].note = val;
  saveGrades();
}

function clearGrades(){
  if(!confirm("Clear all saved blind grades for this mode (" + MODE + ")?")) return;
  for(const row of DATA){ delete GRADES[gKey(MODE, row.id)]; }
  saveGrades();
  render();
}

function prefVsOrig(row, entry, g){
  if(!g || !g.pref) return null;
  if(g.pref === "tie") return "tie";
  const candSide = entry.flip ? "A" : "B";
  return (g.pref === candSide) ? "better" : "worse";
}

function pillClass(lbl){
  if(lbl === "Human") return "p-hum";
  if(lbl === "Mixed") return "p-mix";
  return "p-ai";
}

function renderScoreboard(){
  let graded = 0, intact = 0, better = 0, tie = 0, worse = 0, acceptable = 0;
  let accOuro = 0, acc3h = 0, validCount = 0;
  for(const row of DATA){
    const entry = row[MODE];
    if(!entry) continue;
    validCount++;
    const g = GRADES[gKey(MODE, row.id)];
    if(g && g.meaning && g.pref){
      graded++;
      const p = prefVsOrig(row, entry, g);
      if(g.meaning === "pass") intact++;
      if(p === "better") better++;
      else if(p === "tie") tie++;
      else if(p === "worse") worse++;
      const ok = (g.meaning === "pass" && (p === "better" || p === "tie"));
      if(ok){
        acceptable++;
        if(entry.dets.ouroboros.label === "Human") accOuro++;
        if(entry.is_3h) acc3h++;
      }
    }
  }
  const sb = document.getElementById("scoreboard");
  if(BLIND){
    sb.innerHTML = `
      <div class="stat"><div class="k">Mode</div><div class="v">${MODE === "best8" ? "Best-of-8" : "Greedy"}</div><div class="s">${validCount}/60 valid rewrites</div></div>
      <div class="stat"><div class="k">Graded Progress</div><div class="v">${graded} / ${validCount}</div><div class="s">Meaning + Prose complete</div></div>
      <div class="stat"><div class="k">Blinding</div><div class="v">Protected</div><div class="s">Turn Blind Mode OFF to see unblinded metrics</div></div>
    `;
  } else {
    sb.innerHTML = `
      <div class="stat"><div class="k">Graded (${MODE})</div><div class="v">${graded} / ${validCount}</div><div class="s">Meaning intact: ${intact}/${graded||0}</div></div>
      <div class="stat"><div class="k">Human Prose (Rewrite vs Orig)</div><div class="v">${better} / ${tie} / ${worse}</div><div class="s">Better / Tie / Worse</div></div>
      <div class="stat"><div class="k">Human Acceptable</div><div class="v">${acceptable} / ${graded||0}</div><div class="s">Meaning intact & prose &ge; orig</div></div>
      <div class="stat"><div class="k">Human-Verified Held-Out Ouroboros</div><div class="v">${accOuro}</div><div class="s">Acceptable + Ouroboros Human</div></div>
      <div class="stat"><div class="k">Human-Verified 3-of-3 Human</div><div class="v">${acc3h}</div><div class="s">Acceptable + Smaug/Ouro/RoBERTa</div></div>
    `;
  }
}

function esc(s){
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function render(){
  renderScoreboard();
  const genre = document.getElementById("f-genre").value;
  const st = document.getElementById("f-status").value;
  const q = document.getElementById("f-search").value.trim().toLowerCase();
  const list = document.getElementById("list");
  const html = [];

  for(const row of DATA){
    const entry = row[MODE];
    if(genre !== "all" && row.source !== genre) continue;
    const k = gKey(MODE, row.id);
    const g = GRADES[k] || {};
    const isGraded = Boolean(g.meaning && g.pref);
    if(st === "ungraded" && isGraded) continue;
    if(st === "graded" && !isGraded) continue;
    if(!BLIND && st === "ouro_hum" && (!entry || entry.dets.ouroboros.label !== "Human")) continue;
    if(!BLIND && st === "all3_hum" && (!entry || !entry.is_3h)) continue;
    if(q && !(row.id.toLowerCase().includes(q) || row.orig_text.toLowerCase().includes(q) || (entry && entry.text.toLowerCase().includes(q)))) continue;

    if(!entry){
      html.push(`<article><div class="card-head"><h2>${esc(row.id)} <span class="tag">${esc(row.source)}</span></h2><span class="tag">No valid rewrite in ${MODE}</span></div><div class="side"><p class="passage">${esc(row.orig_text)}</p></div></article>`);
      continue;
    }

    const showReveal = (!BLIND || Boolean(REVEALED[k]));
    const aText = entry.flip ? entry.text : row.orig_text;
    const bText = entry.flip ? row.orig_text : entry.text;
    const aRole = entry.flip ? "sft17b_v2 Rewrite" : "Original (AI)";
    const bRole = entry.flip ? "Original (AI)" : "sft17b_v2 Rewrite";

    const d = entry.dets;
    const pvo = prefVsOrig(row, entry, g);

    html.push(`<article>
      <div class="card-head">
        <h2>${esc(row.id)} <span class="tag">${esc(row.source)}</span> ${isGraded ? '<span class="tag" style="background:#2f8f6b">Graded</span>' : ''}</h2>
        <button onclick="toggleReveal('${row.id}')" style="font-size:12.5px;padding:4px 10px">${showReveal ? 'Hide Reveal' : 'Reveal Card'}</button>
      </div>
      <div class="sides">
        <div class="side">
          <div class="side-label"><h3>Passage A</h3>${showReveal ? `<span class="pill ${entry.flip ? 'p-hum' : 'p-neu'}">${aRole}</span>` : ''}</div>
          <p class="passage">${esc(aText)}</p>
        </div>
        <div class="side">
          <div class="side-label"><h3>Passage B</h3>${showReveal ? `<span class="pill ${!entry.flip ? 'p-hum' : 'p-neu'}">${bRole}</span>` : ''}</div>
          <p class="passage">${esc(bText)}</p>
        </div>
      </div>
      <div class="grade-bar">
        <div class="grade-group">
          <span>Meaning equivalent?</span>
          <button class="gbtn ${g.meaning==='pass'?'sel-good':''}" onclick="setGrade('${row.id}','meaning','pass')">Intact</button>
          <button class="gbtn ${g.meaning==='borderline'?'sel-mid':''}" onclick="setGrade('${row.id}','meaning','borderline')">Borderline</button>
          <button class="gbtn ${g.meaning==='fail'?'sel-bad':''}" onclick="setGrade('${row.id}','meaning','fail')">Failed</button>
        </div>
        <div class="grade-group">
          <span>Better prose?</span>
          <button class="gbtn ${g.pref==='A'?'sel-pref':''}" onclick="setGrade('${row.id}','pref','A')">Prefer A</button>
          <button class="gbtn ${g.pref==='tie'?'sel-pref':''}" onclick="setGrade('${row.id}','pref','tie')">Tie</button>
          <button class="gbtn ${g.pref==='B'?'sel-pref':''}" onclick="setGrade('${row.id}','pref','B')">Prefer B</button>
        </div>
        <input type="text" class="note-in" placeholder="Optional note (drift, awkwardness)..." value="${esc(g.note || '')}" onchange="setNote('${row.id}', this.value)">
      </div>
      <div class="reveal-box ${showReveal ? '' : 'hidden'}">
        <span class="pill ${pillClass(d.ouroboros.label)}">Ouroboros (held-out): ${d.ouroboros.label} (${d.ouroboros.score}%)</span>
        <span class="pill ${pillClass(d.smaug.label)}">Smaug: ${d.smaug.label} (${d.smaug.score}%)</span>
        <span class="pill ${pillClass(d.roberta.label)}">RoBERTa: ${d.roberta.label} (${d.roberta.score}%)</span>
        <span class="pill ${pillClass(d.desklib.label)}">Desklib: ${d.desklib.label} (${d.desklib.score}%)</span>
        <span class="pill p-neu">Word edit: ${entry.wed_pct}%</span>
        <span class="pill p-neu">2-way NLI: ${entry.nli_min}</span>
        ${pvo ? `<span class="pill p-neu">Your prose vote vs orig: <b>${pvo}</b></span>` : ''}
      </div>
    </article>`);
  }
  list.innerHTML = html.join("") || '<div class="panel">No passages match the current filter.</div>';
}

function exportData(fmt){
  const out = [];
  for(const row of DATA){
    const entry = row[MODE];
    const g = GRADES[gKey(MODE, row.id)] || {};
    out.push({
      mode: MODE,
      id: row.id,
      source: row.source,
      has_rewrite: Boolean(entry),
      rewrite_side: entry ? (entry.flip ? "A" : "B") : null,
      human_meaning: g.meaning || null,
      human_raw_pref: g.pref || null,
      human_prose_vs_orig: entry ? prefVsOrig(row, entry, g) : null,
      human_acceptable: Boolean(entry && g.meaning === "pass" && ["better","tie"].includes(prefVsOrig(row, entry, g))),
      note: g.note || "",
      word_edit_pct: entry ? entry.wed_pct : null,
      nli_min: entry ? entry.nli_min : null,
      ouroboros_label: entry ? entry.dets.ouroboros.label : null,
      ouroboros_pct: entry ? entry.dets.ouroboros.score : null,
      smaug_label: entry ? entry.dets.smaug.label : null,
      smaug_pct: entry ? entry.dets.smaug.score : null,
      roberta_label: entry ? entry.dets.roberta.label : null,
      roberta_pct: entry ? entry.dets.roberta.score : null,
      is_3of3_human: entry ? entry.is_3h : false
    });
  }
  let blob, name;
  if(fmt === "json"){
    blob = new Blob([JSON.stringify(out, null, 2)], {type: "application/json"});
    name = `sft17b_v2_${MODE}_human_review.json`;
  } else {
    const cols = Object.keys(out[0]);
    const lines = [cols.join(",")];
    for(const r of out){
      lines.push(cols.map(c => `"${String(r[c] ?? "").replace(/"/g,'""')}"`).join(","));
    }
    blob = new Blob([lines.join("\n")], {type: "text/csv"});
    name = `sft17b_v2_${MODE}_human_review.csv`;
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
}

render();
</script>
</body>
</html>
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    heldout = read_jsonl(HELDOUT_PATH)
    orig_by_id = {x["id"]: x for x in heldout}
    sft_gens = [r for r in read_jsonl(GENS_PATH) if r["arm"] == "sft17b_v2"]

    unique = {x["sha256"]: x["text"] for x in heldout}
    nli_pairs = []
    seen_nli = set()
    for r in sft_gens:
        if r["local_pass"]:
            unique[r["sha256"]] = r["text"]
            key = (r["id"], r["sha256"])
            if key not in seen_nli:
                seen_nli.add(key)
                nli_pairs.append((r["id"], r["sha256"], orig_by_id[r["id"]]["text"], r["text"]))

    dets = score_detectors(unique)
    nli_map = score_nli(nli_pairs)

    by_id = defaultdict(list)
    for r in sft_gens:
        if r["local_pass"]:
            r["nli_min"] = nli_map[(r["id"], r["sha256"])]
            r["nli_pass"] = (r["nli_min"] >= 0.50)
            r["hygiene_pass"] = (len(prose_hygiene.check_hygiene(orig_by_id[r["id"]]["text"], r["text"])) == 0)
        else:
            r["nli_min"] = 0.0
            r["nli_pass"] = False
            r["hygiene_pass"] = False
        by_id[r["id"]].append(r)

    cases = []
    for x in heldout:
        pid = x["id"]
        cands = by_id[pid]
        greedy = next((c for c in cands if c["greedy"] and c["local_pass"]), None)
        pool = [c for c in cands if c["local_pass"] and c["nli_pass"] and c["hygiene_pass"]]
        if not pool:
            pool = [c for c in cands if c["local_pass"] and c["nli_pass"]]
        best8 = (
            min(pool, key=lambda c: 0.5 * (dets[c["sha256"]]["smaug"]["score"] + dets[c["sha256"]]["roberta"]["score"]))
            if pool
            else None
        )

        def pack(obj, salt):
            if obj is None:
                return None
            d = dets[obj["sha256"]]
            flip = int(hashlib.sha256(f"{salt}:{pid}".encode()).hexdigest(), 16) % 2 == 1
            return {
                "text": obj["text"],
                "sha256": obj["sha256"],
                "wed_pct": round(obj["word_edit_dist"] * 100.0, 1),
                "nli_min": obj["nli_min"],
                "hygiene_pass": obj["hygiene_pass"],
                "dets": d,
                "is_3h": all(d[k]["label"] == "Human" for k in ("smaug", "ouroboros", "roberta")),
                "flip": flip,
            }

        cases.append(
            {
                "id": pid,
                "source": x["source"],
                "orig_text": x["text"],
                "orig_dets": dets[x["sha256"]],
                "best8": pack(best8, "b8"),
                "greedy": pack(greedy, "gr"),
            }
        )

    with (OUT_DIR / "sft_v2_cases.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")

    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(cases))
    (OUT_DIR / "review.html").write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'sft_v2_cases.jsonl'} and {OUT_DIR / 'review.html'} ({len(cases)} passages)", flush=True)


if __name__ == "__main__":
    main()
