"""Score all Gemma-4-E4B Pilot Candidates on 4 Local Open Detectors + Two-Way NLI & Prep Blind Gemini Audit.

Selection rules (strictly protecting cross-family transfer):
  - `Ouroboros 1.7B` (`Qwen3` backbone) is 100% HELD-OUT (never touched for candidate selection).
  - For each arm (`gemma4_base`, `gemma4_hybrid`, `gemma4_it`):
      1. `greedy`: Single-shot greedy candidate (`cand_idx == 0`), zero detector reranking!
      2. `best_xfamily`: Among candidates passing `local_clean` (hygiene + anti-dumbing-down craft floor)
         AND two-way `DeBERTa-v3 NLI min >= 0.50`, pick lowest `Open Pangram RoBERTa` AI score
         (tie-broken by `Smaug E4B`). Notice `RoBERTa` is a completely different architecture (`RoBERTa-large`)
         from `Gemma-4`, AND `Ouroboros 1.7B` (`Qwen3`) remains 100% untouched!

Outputs:
  - `results/deslopper-pilot-1227/gemma4_scored.json`
  - `C:/Users/Ant/.gemini/antigravity/brain/3d4b812f-2d4f-4d3d-af38-a717966d055d/scratch/blind_gemma4_1227.jsonl`
  - `runs/gemma4-pilot-1227/blind_gemma4_key.json`
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

from pilot_1227_score import digest, read_jsonl, score_all_detectors, score_nli, summarize_cohort
from slop_diagnostics import analyze_passage

PILOT_PATH = ROOT / "runs/deslopper-pilot-1227/pilot15_ai.jsonl"
GENS_PATH = ROOT / "runs/gemma4-pilot-1227/gemma4_candidates.jsonl"
RUN_DIR = ROOT / "runs/gemma4-pilot-1227"
OUT_DIR = STUDY / "results/deslopper-pilot-1227"
BLIND_OUT = Path(r"C:\Users\Ant\.gemini\antigravity\brain\3d4b812f-2d4f-4d3d-af38-a717966d055d\scratch\blind_gemma4_1227.jsonl")

GENRE_LABELS = {
    "amazon_reviews": "Product / Media Review",
    "google_reviews": "Restaurant / Venue Review",
    "news": "News / Journalism",
    "fineweb_edu": "Expository / Educational Essay",
    "reddit_writing_prompts": "Narrative Fiction",
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pilot = read_jsonl(PILOT_PATH)
    orig_by_id = {r["id"]: r for r in pilot}
    gens = read_jsonl(GENS_PATH)

    unique = {}
    for r in pilot:
        unique[digest(r["text"])] = r["text"]

    nli_pairs = []
    for g in gens:
        txt = g["text"].strip()
        if not txt:
            continue
        h = digest(txt)
        unique[h] = txt
        key_arm = f"{g['arm']}_c{g['cand_idx']}"
        nli_pairs.append((g["id"], key_arm, orig_by_id[g["id"]]["text"], txt))

    det_scores = score_all_detectors(unique)
    nli_scores = score_nli(nli_pairs)

    # Attach detector & NLI scores to all candidates
    by_arm_pid = defaultdict(list)
    for g in gens:
        txt = g["text"].strip()
        if not txt:
            continue
        h = digest(txt)
        key_arm = f"{g['arm']}_c{g['cand_idx']}"
        nli = nli_scores.get((g["id"], key_arm), {"fwd": 0.0, "rev": 0.0, "min": 0.0})
        g["nli"] = nli
        g["nli_pass"] = nli["min"] >= 0.50
        g["eligible_clean"] = bool(g["local_clean"] and g["nli_pass"])
        g["detectors"] = det_scores[h]
        g["diagnostics"] = analyze_passage(txt)
        by_arm_pid[(g["arm"], g["id"])].append(g)

    selected = {}  # (mode_arm, pid) -> cand dict
    mode_rows = defaultdict(list)
    for arm in ("gemma4_base", "gemma4_hybrid", "gemma4_it"):
        for r in pilot:
            pid = r["id"]
            cands = by_arm_pid.get((arm, pid), [])
            if not cands:
                continue
            # 1. Greedy single-shot
            greedy_cand = next((c for c in cands if c["greedy"]), cands[0])
            selected[(f"{arm}_greedy", pid)] = greedy_cand
            mode_rows[f"{arm}_greedy"].append(greedy_cand)

            # 2. Best cross-family clean (`RoBERTa` + `Smaug` among `eligible_clean`; Ouroboros 100% untouched!)
            clean_cands = [c for c in cands if c["eligible_clean"]]
            pool = clean_cands if clean_cands else cands
            # Weight RoBERTa (cross-family) 0.65 + Smaug 0.35 so selection cannot game a Gemma-4 backbone quirk
            best_cand = min(
                pool,
                key=lambda c: (
                    0 if c["eligible_clean"] else 1,
                    0.65 * c["detectors"]["roberta"]["score"] + 0.35 * c["detectors"]["smaug"]["score"],
                ),
            )
            selected[(f"{arm}_best", pid)] = best_cand
            mode_rows[f"{arm}_best"].append(best_cand)

    summary = {}
    for mode_name, rows in mode_rows.items():
        s = summarize_cohort(rows, det_scores)
        s["eligible_clean_count"] = sum(1 for x in rows if x["eligible_clean"])
        s["craft_guardrail_pass"] = sum(1 for x in rows if x["craft_guardrail_pass"])
        s["nli_pass_050"] = sum(1 for x in rows if x["nli_pass"])
        s["median_word_edit_pct"] = sorted(x["word_edit_pct"] for x in rows)[len(rows) // 2]
        s["clean_plus_heldout_ouro_human"] = sum(
            1 for x in rows if x["eligible_clean"] and x["detectors"]["ouroboros"]["label"] == "Human"
        )
        s["clean_plus_3of3_human"] = sum(
            1
            for x in rows
            if x["eligible_clean"]
            and all(x["detectors"][d]["label"] == "Human" for d in ("ouroboros", "smaug", "roberta"))
        )
        summary[mode_name] = s

    # Build deduplicated blind A/B pairs for the `*_best` (and any distinct `*_greedy` Human flippers)
    unique_audit_texts = {}  # (pid, text) -> list of mode_names
    for mode_name, rows in mode_rows.items():
        if mode_name.endswith("_best") or mode_name in ("gemma4_base_greedy", "gemma4_it_greedy"):
            for x in rows:
                unique_audit_texts.setdefault((x["id"], x["text"]), []).append(mode_name)

    raw_blind = []
    for (pid, cand_txt), modes in unique_audit_texts.items():
        orig = orig_by_id[pid]
        raw_blind.append((pid, orig["source"], modes, orig["text"], cand_txt))

    rng = random.Random(2026122702)
    rng.shuffle(raw_blind)

    blind_rows = []
    secret_key = {}
    for idx, (pid, src, modes, orig_txt, cand_txt) in enumerate(raw_blind, 1):
        pair_id = f"gpair_{idx:02d}"
        cand_is_a = rng.random() < 0.5
        if cand_is_a:
            pa, pb, os_, cs_ = cand_txt, orig_txt, "B", "A"
        else:
            pa, pb, os_, cs_ = orig_txt, cand_txt, "A", "B"
        blind_rows.append(
            {
                "pair_id": pair_id,
                "genre": GENRE_LABELS.get(src, src),
                "passage_a": pa,
                "passage_b": pb,
            }
        )
        secret_key[pair_id] = {
            "id": pid,
            "source": src,
            "modes": modes,
            "cand_sha256": digest(cand_txt),
            "orig_side": os_,
            "cand_side": cs_,
        }

    # Note: BLIND_OUT is written on Windows path if accessible, or in RUN_DIR for Windows copy
    wsl_blind = RUN_DIR / "blind_gemma4_1227.jsonl"
    with wsl_blind.open("w", encoding="utf-8") as f:
        for row in blind_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (RUN_DIR / "blind_gemma4_key.json").write_text(json.dumps(secret_key, indent=2), encoding="utf-8")

    out_payload = {
        "summary": summary,
        "selected": {f"{m}::{pid}": val for (m, pid), val in selected.items()},
        "all_candidates_count": len(gens),
        "blind_pairs_count": len(blind_rows),
    }
    (OUT_DIR / "gemma4_scored.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Prepared {len(blind_rows)} unique blinded Gemma-4 pairs at {wsl_blind}")


if __name__ == "__main__":
    main()
