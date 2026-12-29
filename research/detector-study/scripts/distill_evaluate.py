"""Evaluate distilled Qwen3-1.7B-Base (untuned few-shot vs SFT vs SFT+DPO) on 60 frozen held-out passages.

Scores all locally-valid held-out generations + 60 originals on local RTX 4080 with:
  - Ouroboros 1.7B (100% HELD-OUT: never touched during mining or training!)
  - Open Pangram RoBERTa-large
  - Desklib v1.01
  - Two-way DeBERTa-v3 NLI entailment (orig <-> rewrite)

Joins with Smaug E4B scores from Colab and writes results/distill-1219/RESULTS.md and summary.json.
"""

import gc
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
HELDOUT_PATH = ROOT / "runs/frontier-1219/inputs.jsonl"
TRAIN_OUT = ROOT / "runs/distill-1219/train_out"
OUT_DIR = STUDY / "results/distill-1219"

MODELS = {
    "ouroboros": ("Jour/ouroboros-detector", "04e03a11d40d4d330a66162158f42ce217c5f4ce"),
    "roberta": ("pangram/editlens_roberta-large", "f93e1ace74528cfb48f337ab2fe946fb71a728cb"),
    "desklib": ("desklib/ai-text-detector-v1.01", "5fdea974cd4287c61674951ec78803aa274e2fb7"),
}
NLI_REPO = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_REV = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
ARMS = ("base17b_fewshot", "sft17b", "dpo17b")
CORE_DETS = ("smaug", "ouroboros", "roberta")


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
    from transformers import AutoConfig, AutoModel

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


@torch.inference_mode()
def score_nli(pairs: list) -> dict:
    p = snap_path(NLI_REPO, NLI_REV)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(p, local_files_only=True).cuda().eval()
    out = {}
    bs = 16
    for i in range(0, len(pairs), bs):
        batch = pairs[i : i + bs]
        origs = [a for _, _, a, _ in batch]
        cands = [b for _, _, _, b in batch]
        enc_f = tok(origs, cands, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pf = clf(**enc_f).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        enc_r = tok(cands, origs, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pr = clf(**enc_r).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        for (pid, h, _, _), f_sc, r_sc in zip(batch, pf, pr):
            out[(pid, h)] = {"fwd": round(f_sc, 4), "rev": round(r_sc, 4), "min": round(min(f_sc, r_sc), 4)}
    del clf
    free_gpu()
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    heldout = read_jsonl(HELDOUT_PATH)
    orig_by_id = {x["id"]: x for x in heldout}
    gens = read_jsonl(TRAIN_OUT / "heldout_gens.jsonl")
    smaug = {
        r["sha256"]: {"label": r["label"], "score": r["document_pct"] / 100.0}
        for r in read_jsonl(TRAIN_OUT / "smaug_eval.jsonl")
    }

    unique = {x["sha256"]: x["text"] for x in heldout}
    nli_pairs = []
    seen_nli = set()
    for r in gens:
        if r["local_pass"]:
            unique[r["sha256"]] = r["text"]
            key = (r["id"], r["sha256"])
            if key not in seen_nli:
                seen_nli.add(key)
                nli_pairs.append((r["id"], r["sha256"], orig_by_id[r["id"]]["text"], r["text"]))

    local_scores = {h: {} for h in unique}
    loaders = {"ouroboros": load_ouroboros, "roberta": load_roberta, "desklib": load_desklib}
    for name, (repo, rev) in MODELS.items():
        path = snap_path(repo, rev)
        print(f"Scoring {len(unique)} texts with {name}...", flush=True)
        clf = loaders[name](path)
        for i, (h, text) in enumerate(unique.items(), 1):
            local_scores[h][name] = clf(text)
            if i % 200 == 0 or i == len(unique):
                print(f"  {name}: {i}/{len(unique)}", flush=True)
        del clf
        free_gpu()

    print(f"Scoring {len(nli_pairs)} pairs with two-way DeBERTa-v3 NLI...", flush=True)
    nli_map = score_nli(nli_pairs)

    det_scores = {}
    for h in unique:
        det_scores[h] = {
            "smaug": smaug[h],
            "ouroboros": local_scores[h]["ouroboros"],
            "roberta": local_scores[h]["roberta"],
            "desklib": local_scores[h]["desklib"],
        }

    # Summarize originals
    orig_summary = {}
    for d in ("smaug", "ouroboros", "roberta", "desklib"):
        cnt = Counter(det_scores[x["sha256"]][d]["label"] for x in heldout)
        orig_summary[d] = {
            "mean_pct": round(float(np.mean([det_scores[x["sha256"]][d]["score"] for x in heldout])) * 100.0, 2),
            "ai": cnt["AI"],
            "mixed": cnt["Mixed"],
            "human": cnt["Human"],
        }

    by_arm_id = defaultdict(list)
    for r in gens:
        if r["local_pass"]:
            nli = nli_map[(r["id"], r["sha256"])]
            r["nli_min"] = nli["min"]
            r["nli_pass"] = (nli["min"] >= 0.50)
        else:
            r["nli_min"] = 0.0
            r["nli_pass"] = False
        by_arm_id[(r["arm"], r["id"])].append(r)

    summary = {"n_passages": len(heldout), "originals": orig_summary, "arms": {}, "sample_wins": []}

    for arm in ARMS:
        # 1) Single-shot greedy (unattended, no detector reranking!)
        g_valid = 0
        g_nli_pass = 0
        g_weds = []
        g_dets = {d: {"human": 0, "non_ai": 0, "scores": []} for d in ("smaug", "ouroboros", "roberta", "desklib")}
        g_3h = 0
        g_nli_3h = 0
        g_nli_ouro_h = 0

        # 2) Best-of-8 selected by Smaug + RoBERTa among NLI-faithful candidates -> evaluate on HELD-OUT Ouroboros!
        b_has_nli = 0
        b_weds = []
        b_dets = {d: {"human": 0, "non_ai": 0, "scores": []} for d in ("smaug", "ouroboros", "roberta", "desklib")}
        b_3h = 0
        b_2h = 0

        for x in heldout:
            pid = x["id"]
            oh = x["sha256"]
            cands = by_arm_id[(arm, pid)]
            greedy = next((c for c in cands if c["greedy"]), None)
            if greedy and greedy["local_pass"]:
                g_valid += 1
                g_weds.append(greedy["word_edit_dist"] * 100.0)
                if greedy["nli_pass"]:
                    g_nli_pass += 1
                gh = greedy["sha256"]
            else:
                gh = oh

            for d in ("smaug", "ouroboros", "roberta", "desklib"):
                lbl = det_scores[gh][d]["label"]
                g_dets[d]["scores"].append(det_scores[gh][d]["score"] * 100.0)
                if lbl == "Human":
                    g_dets[d]["human"] += 1
                if lbl != "AI":
                    g_dets[d]["non_ai"] += 1
            is_g_3h = all(det_scores[gh][d]["label"] == "Human" for d in CORE_DETS)
            if is_g_3h:
                g_3h += 1
                if greedy and greedy["nli_pass"]:
                    g_nli_3h += 1
            if greedy and greedy["nli_pass"] and det_scores[gh]["ouroboros"]["label"] == "Human":
                g_nli_ouro_h += 1

            # Best-of-8 (NLI-faithful, selected by Smaug+RoBERTa only -> Ouroboros 100% held-out!)
            nli_cands = [c for c in cands if c["local_pass"] and c["nli_pass"]]
            if nli_cands:
                b_has_nli += 1
                chosen = min(
                    nli_cands,
                    key=lambda c: 0.5 * (det_scores[c["sha256"]]["smaug"]["score"] + det_scores[c["sha256"]]["roberta"]["score"]),
                )
                bh = chosen["sha256"]
                b_weds.append(chosen["word_edit_dist"] * 100.0)
            else:
                chosen = None
                bh = oh

            for d in ("smaug", "ouroboros", "roberta", "desklib"):
                lbl = det_scores[bh][d]["label"]
                b_dets[d]["scores"].append(det_scores[bh][d]["score"] * 100.0)
                if lbl == "Human":
                    b_dets[d]["human"] += 1
                if lbl != "AI":
                    b_dets[d]["non_ai"] += 1
            n_bh = sum(det_scores[bh][d]["label"] == "Human" for d in CORE_DETS)
            if n_bh == 3:
                b_3h += 1
                if chosen and arm in ("sft17b", "dpo17b"):
                    summary["sample_wins"].append(
                        {
                            "arm": arm,
                            "id": pid,
                            "source": x["source"],
                            "greedy": chosen["greedy"],
                            "word_edit_pct": round(chosen["word_edit_dist"] * 100.0, 1),
                            "nli_min": chosen["nli_min"],
                            "dets": det_scores[bh],
                            "orig_text": x["text"],
                            "new_text": chosen["text"],
                        }
                    )
            if n_bh >= 2:
                b_2h += 1

        summary["arms"][arm] = {
            "greedy": {
                "local_pass": g_valid,
                "nli_pass": g_nli_pass,
                "median_wed_pct": round(float(np.median(g_weds)), 1) if g_weds else None,
                "unanimous_3h": g_3h,
                "nli_and_3h": g_nli_3h,
                "nli_and_heldout_ouro_h": g_nli_ouro_h,
                "dets": {
                    d: {
                        "human": g_dets[d]["human"],
                        "non_ai": g_dets[d]["non_ai"],
                        "mean_pct": round(float(np.mean(g_dets[d]["scores"])), 2),
                    }
                    for d in ("smaug", "ouroboros", "roberta", "desklib")
                },
            },
            "best_of_8_nli_select_smaug_roberta": {
                "passages_with_nli_pass": b_has_nli,
                "median_wed_pct": round(float(np.median(b_weds)), 1) if b_weds else None,
                "unanimous_3h": b_3h,
                "two_of_3h": b_2h,
                "dets": {
                    d: {
                        "human": b_dets[d]["human"],
                        "non_ai": b_dets[d]["non_ai"],
                        "mean_pct": round(float(np.mean(b_dets[d]["scores"])), 2),
                    }
                    for d in ("smaug", "ouroboros", "roberta", "desklib")
                },
            },
        }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write RESULTS.md
    lines = [
        "# Distilled Qwen3-1.7B-Base evaluation on 60 frozen held-out passages",
        "",
        "Trained `Qwen/Qwen3-1.7B-Base` (rank-16 LoRA) on clean, proofread, two-way NLI + Smaug/RoBERTa-verified rewrites mined from 400 disjoint training passages (**Ouroboros 1.7B was never used in mining, filtering, or training**). Evaluated on the exact 60 frozen Step 2 held-out passages.",
        "",
        "## 1. Single-shot unattended greedy rewrite (zero detector reranking, out of 60 passages)",
        "",
        "| Model | Local pass | NLI faithful (>=0.50) | Med edit % | **Held-out Ouroboros** (Hum / mean%) | Smaug (Hum / mean%) | RoBERTa (Hum / mean%) | 3-of-3 Human (all / NLI-faithful) |",
        "|---|---:|---:|---:|---|---|---|---|",
    ]
    for arm in ARMS:
        g = summary["arms"][arm]["greedy"]
        gd = g["dets"]
        med = f"{g['median_wed_pct']:.1f}%" if g["median_wed_pct"] is not None else "-"
        lines.append(
            f"| {arm} | {g['local_pass']}/60 | {g['nli_pass']}/60 | {med} | "
            f"**{gd['ouroboros']['human']}/60** ({gd['ouroboros']['mean_pct']:.1f}%) | "
            f"{gd['smaug']['human']}/60 ({gd['smaug']['mean_pct']:.1f}%) | "
            f"{gd['roberta']['human']}/60 ({gd['roberta']['mean_pct']:.1f}%) | "
            f"{g['unanimous_3h']}/60 ({g['nli_and_3h']}/60) |"
        )

    lines.extend([
        "",
        "## 2. Best-of-8 NLI-faithful (selected by Smaug+RoBERTa only; **Ouroboros 100% held-out**)",
        "",
        "| Model | Passages w/ NLI-pass | Med edit % | **Held-out Ouroboros** (Hum / non-AI / mean%) | Smaug (Hum / mean%) | RoBERTa (Hum / mean%) | 3-of-3 Human | ≥2-of-3 Human |",
        "|---|---:|---:|---|---|---|---|---|",
    ])
    for arm in ARMS:
        b = summary["arms"][arm]["best_of_8_nli_select_smaug_roberta"]
        bd = b["dets"]
        med = f"{b['median_wed_pct']:.1f}%" if b["median_wed_pct"] is not None else "-"
        lines.append(
            f"| {arm} | {b['passages_with_nli_pass']}/60 | {med} | "
            f"**{bd['ouroboros']['human']}/60** / {bd['ouroboros']['non_ai']}/60 ({bd['ouroboros']['mean_pct']:.1f}%) | "
            f"{bd['smaug']['human']}/60 ({bd['smaug']['mean_pct']:.1f}%) | "
            f"{bd['roberta']['human']}/60 ({bd['roberta']['mean_pct']:.1f}%) | "
            f"{b['unanimous_3h']}/60 | {b['two_of_3h']}/60 |"
        )

    if summary["sample_wins"]:
        lines.extend(["", "## 3. Sample distilled 1.7B NLI-faithful 3-of-3 Human wins", ""])
        shown = 0
        seen_ids = set()
        for w in sorted(summary["sample_wins"], key=lambda x: (x["arm"] != "dpo17b", x["word_edit_pct"])):
            if (w["arm"], w["id"]) in seen_ids:
                continue
            seen_ids.add((w["arm"], w["id"]))
            shown += 1
            if shown > 6:
                break
            d = w["dets"]
            lines.append(
                f"### {w['arm']} — {w['id']} ({w['source']}, edit={w['word_edit_pct']}%, NLI_min={w['nli_min']}, greedy={w['greedy']})"
            )
            lines.append(
                f"- **Scores:** Ouroboros {d['ouroboros']['score']*100:.1f}% ({d['ouroboros']['label']}), "
                f"Smaug {d['smaug']['score']*100:.1f}% ({d['smaug']['label']}), "
                f"RoBERTa {d['roberta']['score']*100:.1f}% ({d['roberta']['label']}), "
                f"Desklib {d['desklib']['score']*100:.1f}% ({d['desklib']['label']})"
            )
            lines.append(f"- **Original:** {w['orig_text']}")
            lines.append(f"- **1.7B Rewrite:** {w['new_text']}")
            lines.append("")

    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
