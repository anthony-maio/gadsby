"""Evaluate Step 2 edit-budget frontier outputs across 4 open detectors.

Reads from runs/frontier-1219/:
  - inputs.jsonl
  - out/candidates.jsonl
  - out/judged.jsonl
  - out/smaug.jsonl

Scores all unique originals + locally-valid candidates on local RTX 4080 with:
  - Ouroboros 1.7B (Jour/ouroboros-detector)
  - Open Pangram RoBERTa-large (pangram/editlens_roberta-large)
  - Desklib v1.01 (desklib/ai-text-detector-v1.01)

Writes results/frontier-1219/scores.jsonl, summary.json, and RESULTS.md.
"""

import gc
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
RUN_DIR = ROOT / "runs/frontier-1219"
OUT_DIR = STUDY / "results/frontier-1219"

MODELS = {
    "ouroboros": ("Jour/ouroboros-detector", "04e03a11d40d4d330a66162158f42ce217c5f4ce"),
    "roberta": ("pangram/editlens_roberta-large", "f93e1ace74528cfb48f337ab2fe946fb71a728cb"),
    "desklib": ("desklib/ai-text-detector-v1.01", "5fdea974cd4287c61674951ec78803aa274e2fb7"),
}
ARMS = (
    "sent1_inst",
    "sent1_base",
    "sent3_inst",
    "half_inst",
    "half_base",
    "full_inst",
    "full_base",
)
CORE_DETS = ("smaug", "ouroboros", "roberta")


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_snapshot(repo: str, rev: str) -> Path:
    cache_path = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / rev
    )
    if cache_path.is_dir() and (cache_path / "config.json").is_file():
        return cache_path
    token = os.environ.get("HF_TOKEN")
    if not token:
        win_tok = Path("/mnt/c/Users/Ant/.cache/huggingface/token")
        if win_tok.is_file():
            token = win_tok.read_text(encoding="utf-8").strip()
    downloaded = snapshot_download(repo, revision=rev, token=token)
    return Path(downloaded)


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_ouroboros(path: Path):
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    ouro_src = Path.home() / ".cache/gadsby-probes/ouroboros-9088b72/src"
    if ouro_src.is_dir() and str(ouro_src) not in sys.path:
        sys.path.insert(0, str(ouro_src))
    from ouroboros.infer.predict import Predictor

    model = Predictor.from_pretrained(path, device="cuda")

    def classify(text: str):
        r = model.predict(text)
        return {
            "label": {"human": "Human", "mixed": "Mixed", "ai": "AI"}[r.document_label],
            "score": float(r.weighted_ai_fraction),
        }

    return classify


def load_roberta(path: Path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).cuda().eval()

    @torch.inference_mode()
    def classify(text: str):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
        probs = clf(**enc).logits.float().softmax(dim=-1)[0]
        bucket = int(probs.argmax())
        score = float((probs * torch.arange(4, device=probs.device)).sum() / 3)
        return {"label": ("Human", "Mixed", "Mixed", "AI")[bucket], "score": score, "bucket": bucket}

    return classify


def load_desklib(path: Path):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    weights = load_file(path / "model.safetensors")
    head = torch.nn.Linear(weights["classifier.weight"].shape[1], 1)
    head.load_state_dict(
        {k.removeprefix("classifier."): v for k, v in weights.items() if k.startswith("classifier.")}
    )
    head = head.cuda().eval()
    backbone = AutoModel.from_config(AutoConfig.from_pretrained(path, local_files_only=True))
    backbone.load_state_dict(
        {k.removeprefix("model."): v for k, v in weights.items() if k.startswith("model.")},
        strict=True,
    )
    backbone = backbone.cuda().eval()

    @torch.inference_mode()
    def classify(text: str):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=768).to("cuda")
        hidden = backbone(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        score = head(mean).sigmoid().item()
        return {"label": "AI" if score >= 0.5 else "Human", "score": float(score)}

    return classify


def score_local(unique: dict, cache_path: Path) -> dict:
    existing = {}
    if cache_path.exists():
        for r in read_jsonl(cache_path):
            existing[r["sha256"]] = r
    scores = {h: existing.get(h, {"sha256": h}) for h in unique}

    loaders = {"ouroboros": load_ouroboros, "roberta": load_roberta, "desklib": load_desklib}
    for name, (repo, rev) in MODELS.items():
        todo = [h for h in unique if name not in scores[h]]
        if not todo:
            print(f"{name}: all {len(unique)} cached.", flush=True)
            continue
        path = ensure_snapshot(repo, rev)
        print(f"Scoring {len(todo)} texts with {name}...", flush=True)
        clf = loaders[name](path)
        for i, h in enumerate(todo, 1):
            scores[h][name] = clf(unique[h])
            if i % 200 == 0 or i == len(todo):
                print(f"  {name}: {i}/{len(todo)}", flush=True)
        del clf
        free_gpu()

    with cache_path.open("w", encoding="utf-8") as f:
        for h, row in scores.items():
            f.write(json.dumps(row) + "\n")
    return scores


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inputs = read_jsonl(RUN_DIR / "inputs.jsonl")
    candidates = read_jsonl(RUN_DIR / "out/candidates.jsonl")
    judged = read_jsonl(RUN_DIR / "out/judged.jsonl")
    smaug_list = read_jsonl(RUN_DIR / "out/smaug.jsonl")

    smaug = {
        r["sha256"]: {"label": r["label"], "score": r["document_pct"] / 100.0}
        for r in smaug_list
    }
    judge_map = {(r["id"], r["sha256"]): r for r in judged}

    unique = {}
    for x in inputs:
        unique[x["sha256"]] = x["text"]
    for c in candidates:
        if c.get("local_pass"):
            unique[c["sha256"]] = c["text"]

    local_scores = score_local(unique, OUT_DIR / "scores.jsonl")
    # Merge Smaug into det_scores
    det_scores = {}
    for h in unique:
        det_scores[h] = {
            "smaug": smaug[h],
            "ouroboros": local_scores[h]["ouroboros"],
            "roberta": local_scores[h]["roberta"],
            "desklib": local_scores[h]["desklib"],
        }

    # Baseline originals
    orig_summary = {}
    for det in ("smaug", "ouroboros", "roberta", "desklib"):
        cnt = Counter(det_scores[x["sha256"]][det]["label"] for x in inputs)
        mean_sc = float(np.mean([det_scores[x["sha256"]][det]["score"] for x in inputs])) * 100.0
        orig_summary[det] = {
            "mean_pct": round(mean_sc, 2),
            "ai": cnt["AI"],
            "mixed": cnt["Mixed"],
            "human": cnt["Human"],
        }

    # Group candidates by (arm, id)
    by_arm_id = defaultdict(list)
    for c in candidates:
        j = judge_map.get((c["id"], c["sha256"]))
        c["meaning_pass"] = bool(j and j["meaning_pass"])
        c["prose"] = j["prose"] if j else "unjudged"
        c["acceptable"] = bool(j and j["acceptable"])
        by_arm_id[(c["arm"], c["id"])].append(c)

    arm_summaries = {}
    best_wins = []

    for arm in ARMS:
        all_c = [c for x in inputs for c in by_arm_id[(arm, x["id"])]]
        local_ok = [c for c in all_c if c["local_pass"]]
        mp_ok = [c for c in local_ok if c["meaning_pass"]]
        acc_ok = [c for c in local_ok if c["acceptable"]]

        med_edit = round(float(np.median([c["word_edit_dist"] for c in acc_ok])) * 100.0, 1) if acc_ok else None
        all_med_edit = round(float(np.median([c["word_edit_dist"] for c in local_ok])) * 100.0, 1) if local_ok else None

        # Passage-level metrics (out of N=60 passages)
        passages_with_acc = 0
        oracle_human = Counter()
        oracle_non_ai = Counter()
        unanimous_3_human = 0
        unanimous_3_non_ai = 0
        two_of_three_human = 0

        # Anti-Goodharting held-out transfer:
        # Select best acceptable candidate using 2 selectors (lowest mean score of the 2),
        # evaluate on the 3rd held-out detector!
        # If no acceptable candidate exists for a passage, keep original.
        transfer = {
            "hold_ouroboros": {"selectors": ("smaug", "roberta"), "human": 0, "non_ai": 0, "scores": [], "drops": []},
            "hold_roberta": {"selectors": ("smaug", "ouroboros"), "human": 0, "non_ai": 0, "scores": [], "drops": []},
            "hold_smaug": {"selectors": ("ouroboros", "roberta"), "human": 0, "non_ai": 0, "scores": [], "drops": []},
        }

        genre_3of3 = Counter()
        genre_hold_ouro = Counter()

        for x in inputs:
            pid = x["id"]
            oh = x["sha256"]
            cands = [c for c in by_arm_id[(arm, pid)] if c["acceptable"]]
            if cands:
                passages_with_acc += 1

            # Oracle per detector among acceptable candidates
            for det in ("smaug", "ouroboros", "roberta", "desklib"):
                if any(det_scores[c["sha256"]][det]["label"] == "Human" for c in cands):
                    oracle_human[det] += 1
                if any(det_scores[c["sha256"]][det]["label"] != "AI" for c in cands):
                    oracle_non_ai[det] += 1

            # Unanimous 3-of-3 (smaug + ouroboros + roberta) on the SAME acceptable candidate
            best_3h = [
                c for c in cands
                if all(det_scores[c["sha256"]][d]["label"] == "Human" for d in CORE_DETS)
            ]
            best_3na = [
                c for c in cands
                if all(det_scores[c["sha256"]][d]["label"] != "AI" for d in CORE_DETS)
            ]
            best_2h = [
                c for c in cands
                if sum(det_scores[c["sha256"]][d]["label"] == "Human" for d in CORE_DETS) >= 2
            ]
            if best_3h:
                unanimous_3_human += 1
                genre_3of3[x["source"]] += 1
                c0 = min(best_3h, key=lambda c: c["word_edit_dist"])
                best_wins.append({
                    "arm": arm,
                    "id": pid,
                    "source": x["source"],
                    "word_edit_pct": round(c0["word_edit_dist"] * 100.0, 1),
                    "prose": c0["prose"],
                    "scores": {d: det_scores[c0["sha256"]][d] for d in CORE_DETS},
                    "orig_text": x["text"],
                    "new_text": c0["text"],
                })
            if best_3na:
                unanimous_3_non_ai += 1
            if best_2h:
                two_of_three_human += 1

            # Held-out transfer selection
            for key, info in transfer.items():
                held_det = key.replace("hold_", "")
                s1, s2 = info["selectors"]
                orig_held = det_scores[oh][held_det]["score"]
                if cands:
                    chosen = min(
                        cands,
                        key=lambda c: 0.5 * (det_scores[c["sha256"]][s1]["score"] + det_scores[c["sha256"]][s2]["score"]),
                    )
                    ch = chosen["sha256"]
                else:
                    ch = oh
                lbl = det_scores[ch][held_det]["label"]
                sc = det_scores[ch][held_det]["score"]
                info["scores"].append(sc * 100.0)
                info["drops"].append((orig_held - sc) * 100.0)
                if lbl == "Human":
                    info["human"] += 1
                    if key == "hold_ouroboros":
                        genre_hold_ouro[x["source"]] += 1
                if lbl != "AI":
                    info["non_ai"] += 1

        transfer_out = {}
        for key, info in transfer.items():
            transfer_out[key] = {
                "human": info["human"],
                "non_ai": info["non_ai"],
                "mean_pct": round(float(np.mean(info["scores"])), 2),
                "mean_drop_pp": round(float(np.mean(info["drops"])), 2),
                "median_drop_pp": round(float(np.median(info["drops"])), 3),
            }

        arm_summaries[arm] = {
            "total_cands": len(all_c),
            "local_pass": len(local_ok),
            "meaning_pass": len(mp_ok),
            "acceptable": len(acc_ok),
            "passages_with_acceptable": passages_with_acc,
            "median_word_edit_pct_acc": med_edit,
            "median_word_edit_pct_all": all_med_edit,
            "oracle_human": dict(oracle_human),
            "oracle_non_ai": dict(oracle_non_ai),
            "unanimous_3_human": unanimous_3_human,
            "unanimous_3_non_ai": unanimous_3_non_ai,
            "two_of_three_human": two_of_three_human,
            "transfer": transfer_out,
            "genre_3of3_human": dict(genre_3of3),
            "genre_hold_ouro_human": dict(genre_hold_ouro),
        }

    summary = {
        "n_passages": len(inputs),
        "unique_scored_texts": len(unique),
        "originals": orig_summary,
        "arms": arm_summaries,
        "sample_unanimous_wins": best_wins[:15],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build concise RESULTS.md
    lines = [
        "# Edit-budget vs. cross-detector frontier (60 fresh passages)",
        "",
        f"Evaluated **{len(inputs)}** fresh, disjoint EditLens passages (12 per genre across 5 genres, 80–130 words, >=5 sentences) across 7 edit-budget arms (8 samples/passage/arm) using `Qwen3-14B` (instruct) and `Qwen3-14B-Base` (few-shot), blind meaning + A/B prose judging (`Qwen3-14B` thinking), and 4 open detectors (Smaug E4B, Ouroboros 1.7B, Open Pangram RoBERTa-large, Desklib v1.01).",
        "",
        "## Originals baseline (60 fresh passages)",
        "",
        "| Detector | Mean AI score | AI / Mixed / Human |",
        "|---|---:|---|",
    ]
    for det in ("smaug", "ouroboros", "roberta", "desklib"):
        o = orig_summary[det]
        lines.append(f"| {det} | {o['mean_pct']:.2f}% | {o['ai']} / {o['mixed']} / {o['human']} |")

    lines.extend([
        "",
        "## Frontier table: edit distance, acceptability, and cross-detector flips (out of 60 passages)",
        "",
        "| Arm | Med word edit % | Passages w/ acceptable | Acceptable cands | 3-of-3 Human | 3-of-3 non-AI | 2-of-3 Human |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        a = arm_summaries[arm]
        med = f"{a['median_word_edit_pct_acc']:.1f}%" if a["median_word_edit_pct_acc"] is not None else "-"
        lines.append(
            f"| {arm} | {med} | {a['passages_with_acceptable']}/60 | "
            f"{a['acceptable']}/{a['total_cands']} | {a['unanimous_3_human']}/60 | "
            f"{a['unanimous_3_non_ai']}/60 | {a['two_of_three_human']}/60 |"
        )

    lines.extend([
        "",
        "## Anti-Goodharting held-out transfer (select acceptable rewrite by 2 detectors, evaluate on held-out 3rd)",
        "",
        "| Arm | Hold out Ouroboros (Hum / non-AI / mean%) | Hold out RoBERTa (Hum / non-AI / mean%) | Hold out Smaug (Hum / non-AI / mean%) |",
        "|---|---|---|---|",
    ])
    for arm in ARMS:
        t = arm_summaries[arm]["transfer"]
        def ft(k):
            x = t[k]
            return f"{x['human']}/60 / {x['non_ai']}/60 / {x['mean_pct']:.1f}% ({x['mean_drop_pp']:+.1f}pp)"
        lines.append(f"| {arm} | {ft('hold_ouroboros')} | {ft('hold_roberta')} | {ft('hold_smaug')} |")

    lines.extend([
        "",
        "## Per-detector oracle (best of 8 acceptable candidates per passage, Human / non-AI out of 60)",
        "",
        "| Arm | Smaug | Ouroboros | Open Pangram RoBERTa | Desklib |",
        "|---|---|---|---|---|",
    ])
    for arm in ARMS:
        a = arm_summaries[arm]
        def fo(d):
            return f"{a['oracle_human'].get(d, 0)} / {a['oracle_non_ai'].get(d, 0)}"
        lines.append(f"| {arm} | {fo('smaug')} | {fo('ouroboros')} | {fo('roberta')} | {fo('desklib')} |")

    if best_wins:
        lines.extend(["", "## Sample unanimous 3-of-3 Human acceptable wins", ""])
        for w in best_wins[:5]:
            lines.append(
                f"### {w['arm']} — {w['id']} ({w['source']}, word edit {w['word_edit_pct']}%, prose={w['prose']})"
            )
            lines.append(f"- **Original:** {w['orig_text']}")
            lines.append(f"- **Rewrite:** {w['new_text']}")
            lines.append("")

    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
