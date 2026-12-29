"""Score the Dec 27 Deslopper 15-Passage Pilot & Pre-2023 Human Baselines on Local RTX 4080.

Evaluates:
  - H2 (`human15_pre2021_published.jsonl`): 15 out-of-sample verified pre-2021 published high-craft human passages
  - H1 (`human15_editlens_highcraft.jsonl`): 15 high-craft EditLens `human_written` passages
  - AI Originals (`pilot15_ai.jsonl`): 15 frozen held-out AI passages (3 per genre)
  - Gemini High-Craft Revisions (`pilot15_revisions.jsonl`):
      * `surgical` (~20-38% edit distance: targeted tell & syntactic-slop removal)
      * `editorial` (~40-62% edit distance: 5-pass Content-Contract coarse-to-fine revision)
  - Historical `sft17b_v2` rewrites on the exact same 15 passages (for head-to-head comparison)

Scores all unique texts on:
  1. Ouroboros 1.7B (100% held-out)
  2. Smaug E4B
  3. Open Pangram RoBERTa (`pangram/editlens_roberta-large`)
  4. Desklib v1.01
  + Two-way DeBERTa-v3 NLI, `prose_hygiene`, and `slop_diagnostics` (`check_craft_guardrail`).
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import os
import sys
import time
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

import prose_hygiene
from slop_diagnostics import analyze_passage, check_craft_guardrail

RUN_DIR = ROOT / "runs/deslopper-pilot-1227"
OUT_DIR = STUDY / "results/deslopper-pilot-1227"
V2_CASES = STUDY / "results/distill-v2-1224/sft_v2_cases.jsonl"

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


def log(msg: str):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def word_edit_distance_ratio(a: str, b: str) -> float:
    wa, wb = a.split(), b.split()
    if not wa:
        return 0.0
    prev = list(range(len(wb) + 1))
    for i, x in enumerate(wa, 1):
        curr = [i] + [0] * len(wb)
        for j, y in enumerate(wb, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if x == y else 1))
        prev = curr
    return prev[-1] / len(wa)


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
def score_all_detectors(unique: dict[str, str]) -> dict[str, dict]:
    scores = {h: {} for h in unique}

    log(f"Scoring {len(unique)} texts with Ouroboros 1.7B...")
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
            "score": round(float(r.weighted_ai_fraction), 4),
        }
    del om
    free_gpu()

    log(f"Scoring {len(unique)} texts with Open Pangram RoBERTa...")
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
            scores[h]["roberta"] = {"label": ("Human", "Mixed", "Mixed", "AI")[bk], "score": round(float(sc), 4)}
    del rclf
    free_gpu()

    log(f"Scoring {len(unique)} texts with Desklib v1.01...")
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
        scores[h]["desklib"] = {"label": "AI" if sc >= 0.5 else "Human", "score": round(float(sc), 4)}
    del bb, head
    free_gpu()

    log(f"Scoring {len(unique)} texts with Smaug E4B...")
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
            x_t = torch.tensor([ids[j] for j in chunk], dtype=torch.long, device=sm.device)
            seq = torch.cat([x_t, x_t[:, 1:]], dim=1)
            heads = sm(input_ids=seq, attention_mask=torch.ones_like(seq))
            tp_arr = torch.softmax(heads.token_logits[:, x_t.shape[1] :].float(), -1).cpu().numpy()
            sh = torch.softmax(heads.window_logits.float(), -1)
            pc = torch.cat([row @ proj for row in sh.split(1)])
            pr_arr = (pc / pc.sum(dim=1, keepdim=True)).cpu().numpy()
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
                "score": round(float(marg[:, 1:].sum(1).mean()), 4),
            }
    del sm
    free_gpu()
    return scores


@torch.inference_mode()
def score_nli(pairs: list[tuple[str, str, str, str]]) -> dict[tuple[str, str], dict]:
    if not pairs:
        return {}
    log(f"Scoring {len(pairs)} revision pairs with two-way DeBERTa-v3 NLI...")
    p = snap_path(NLI_REPO, NLI_REV)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(p, local_files_only=True).cuda().eval()
    out = {}
    bs = 16
    for i in range(0, len(pairs), bs):
        b = pairs[i : i + bs]
        ef = tok([a for _, _, a, _ in b], [c for _, _, _, c in b], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pf = clf(**ef).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        er = tok([c for _, _, _, c in b], [a for _, _, a, _ in b], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pr = clf(**er).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        for (pid, arm, _, _), f_s, r_s in zip(b, pf, pr):
            out[(pid, arm)] = {"fwd": round(f_s, 4), "rev": round(r_s, 4), "min": round(min(f_s, r_s), 4)}
    del clf
    free_gpu()
    return out


def summarize_cohort(rows: list[dict], det_scores: dict[str, dict]) -> dict:
    n = len(rows)
    if not n:
        return {}
    out = {"n": n}
    for det in ("ouroboros", "smaug", "roberta", "desklib"):
        h_cnt = sum(1 for r in rows if det_scores[digest(r["text"])][det]["label"] == "Human")
        m_cnt = sum(1 for r in rows if det_scores[digest(r["text"])][det]["label"] == "Mixed")
        a_cnt = sum(1 for r in rows if det_scores[digest(r["text"])][det]["label"] == "AI")
        mean_sc = sum(det_scores[digest(r["text"])][det]["score"] for r in rows) / n
        out[det] = {
            "human": h_cnt,
            "mixed": m_cnt,
            "ai": a_cnt,
            "mean_ai_pct": round(100.0 * mean_sc, 2),
        }
    out["unanimous_3of3_human"] = sum(
        1
        for r in rows
        if all(det_scores[digest(r["text"])][d]["label"] == "Human" for d in ("ouroboros", "smaug", "roberta"))
    )
    diags = [analyze_passage(r["text"]) for r in rows]
    out["stylometry"] = {
        "mean_tells": round(sum(d["deslopper_total"] for d in diags) / n, 2),
        "mean_trailing_ing": round(sum(d["trailing_ing_count"] for d in diags) / n, 2),
        "mean_word_len": round(sum(d["avg_word_len"] for d in diags) / n, 2),
        "mean_complex_8ch_pct": round(sum(d["pct_complex_8ch"] for d in diags) / n, 2),
        "mean_mattr40": round(sum(d["mattr40"] for d in diags) / n, 3),
        "mean_rhythm_cv": round(sum(d["rhythm_cv"] for d in diags) / n, 3),
        "mean_opening_div": round(sum(d["opening_diversity"] for d in diags) / n, 3),
    }
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pilot_ai = read_jsonl(RUN_DIR / "pilot15_ai.jsonl")
    h1 = read_jsonl(RUN_DIR / "human15_editlens_highcraft.jsonl")
    h2 = read_jsonl(RUN_DIR / "human15_pre2021_published.jsonl")
    revs_path = RUN_DIR / "pilot15_revisions.jsonl"
    revs_by_id = {r["id"]: r for r in read_jsonl(revs_path)} if revs_path.exists() else {}

    v2_by_id = {}
    if V2_CASES.exists():
        for c in read_jsonl(V2_CASES):
            if c.get("best8") and c["best8"].get("text"):
                v2_by_id[c["id"]] = c["best8"]["text"]

    unique: dict[str, str] = {}
    for lst in (pilot_ai, h1, h2):
        for r in lst:
            unique[digest(r["text"])] = r["text"]

    nli_pairs = []
    for r in pilot_ai:
        pid = r["id"]
        orig = r["text"]
        if pid in v2_by_id:
            t_v2 = v2_by_id[pid]
            unique[digest(t_v2)] = t_v2
            nli_pairs.append((pid, "sft17b_v2", orig, t_v2))
        if pid in revs_by_id:
            for arm in ("surgical", "editorial"):
                t_arm = revs_by_id[pid].get(arm, "").strip()
                if t_arm:
                    unique[digest(t_arm)] = t_arm
                    nli_pairs.append((pid, arm, orig, t_arm))

    det_scores = score_all_detectors(unique)
    nli_scores = score_nli(nli_pairs)

    # Assemble detailed per-passage records
    pilot_records = []
    arm_rows = {"sft17b_v2": [], "surgical": [], "editorial": []}
    for r in pilot_ai:
        pid = r["id"]
        orig = r["text"]
        rec = {
            "id": pid,
            "source": r["source"],
            "generator": r.get("generator", ""),
            "orig_text": orig,
            "orig_diagnostics": analyze_passage(orig),
            "orig_detectors": det_scores[digest(orig)],
            "arms": {},
        }
        arms_src = {}
        if pid in v2_by_id:
            arms_src["sft17b_v2"] = v2_by_id[pid]
        if pid in revs_by_id:
            for arm in ("surgical", "editorial"):
                if revs_by_id[pid].get(arm):
                    arms_src[arm] = revs_by_id[pid][arm].strip()
            rec["content_contract"] = revs_by_id[pid].get("content_contract", [])

        for arm, txt in arms_src.items():
            ok_craft, craft_reasons, craft_cmp = check_craft_guardrail(orig, txt)
            hyg_fails = prose_hygiene.check_hygiene(orig, txt)
            wed = round(100.0 * word_edit_distance_ratio(orig, txt), 1)
            rec["arms"][arm] = {
                "text": txt,
                "word_edit_pct": wed,
                "hygiene_pass": len(hyg_fails) == 0,
                "hygiene_fails": hyg_fails,
                "craft_guardrail_pass": ok_craft,
                "craft_guardrail_reasons": craft_reasons,
                "craft_comparison": craft_cmp,
                "diagnostics": analyze_passage(txt),
                "nli": nli_scores.get((pid, arm), {}),
                "detectors": det_scores[digest(txt)],
            }
            arm_rows[arm].append({"id": pid, "source": r["source"], "text": txt, **rec["arms"][arm]})
        pilot_records.append(rec)

    summary = {
        "cohorts": {
            "H2_pre2021_published_human": summarize_cohort(h2, det_scores),
            "H1_editlens_highcraft_human": summarize_cohort(h1, det_scores),
            "pilot15_ai_originals": summarize_cohort(pilot_ai, det_scores),
        },
        "arms": {},
    }
    for arm, rows in arm_rows.items():
        if not rows:
            continue
        base = summarize_cohort(rows, det_scores)
        base["craft_guardrail_pass"] = sum(1 for x in rows if x["craft_guardrail_pass"])
        base["hygiene_pass"] = sum(1 for x in rows if x["hygiene_pass"])
        base["nli_pass_050"] = sum(1 for x in rows if x["nli"].get("min", 0.0) >= 0.50)
        base["median_word_edit_pct"] = sorted(x["word_edit_pct"] for x in rows)[len(rows) // 2]
        summary["arms"][arm] = base

    human_records = {
        "H2_pre2021_published": [
            {**r, "detectors": det_scores[digest(r["text"])]} for r in h2
        ],
        "H1_editlens_highcraft": [
            {**r, "detectors": det_scores[digest(r["text"])]} for r in h1
        ],
    }

    full_out = {
        "summary": summary,
        "pilot_records": pilot_records,
        "human_records": human_records,
    }
    (OUT_DIR / "scored_pilot.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    log(f"Saved {OUT_DIR / 'scored_pilot.json'}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
