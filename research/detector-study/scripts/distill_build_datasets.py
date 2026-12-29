"""Score mined teacher candidates locally on Open Pangram RoBERTa + two-way DeBERTa NLI
(keeping Ouroboros 100% held-out!), then build SFT and fidelity-aware DPO training sets.

Reads from runs/distill-1219/mine_out/:
  - mined.jsonl
  - smaug.jsonl

Writes to runs/distill-1219/:
  - scored_mined.jsonl
  - sft_train.jsonl
  - dpo_train.jsonl
  - dataset_stats.json
"""

import gc
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
RUN_DIR = ROOT / "runs/distill-1219"
MINE_OUT = RUN_DIR / "mine_out"

ROBERTA_REPO = "pangram/editlens_roberta-large"
ROBERTA_REV = "f93e1ace74528cfb48f337ab2fe946fb71a728cb"
NLI_REPO = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_REV = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"

PROMPT_TEMPLATE = (
    "Rewrite the following passage in plain, natural human prose while keeping every fact, "
    "name, number, and meaning intact.\n\n"
    "Passage:\n{orig}\n\n"
    "Rewrite:\n"
)


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(p: Path, rows):
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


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
def score_roberta(unique: dict) -> dict:
    p = snap_path(ROBERTA_REPO, ROBERTA_REV)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(p, local_files_only=True).cuda().eval()
    out = {}
    items = list(unique.items())
    for i, (h, text) in enumerate(items, 1):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
        probs = clf(**enc).logits.float().softmax(dim=-1)[0]
        bucket = int(probs.argmax())
        score = float((probs * torch.arange(4, device=probs.device)).sum() / 3)
        out[h] = {"label": ("Human", "Mixed", "Mixed", "AI")[bucket], "score": score}
        if i % 200 == 0 or i == len(items):
            print(f"  roberta: {i}/{len(items)}", flush=True)
    del clf
    free_gpu()
    return out


@torch.inference_mode()
def score_two_way_nli(rows: list) -> list:
    """Compute (forward: orig->cand, reverse: cand->orig) entailment probabilities."""
    p = snap_path(NLI_REPO, NLI_REV)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(p, local_files_only=True).cuda().eval()
    ent_idx = 0  # MoritzLaurer DeBERTa-v3 MNLI: 0=entailment, 1=neutral, 2=contradiction
    bs = 16
    fwd_scores, rev_scores = [], []
    for i in range(0, len(rows), bs):
        batch = rows[i : i + bs]
        origs = [r["orig_text"] for r in batch]
        cands = [r["clean_text"] for r in batch]
        enc_f = tok(origs, cands, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pf = clf(**enc_f).logits.float().softmax(dim=-1)[:, ent_idx].cpu().tolist()
        enc_r = tok(cands, origs, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pr = clf(**enc_r).logits.float().softmax(dim=-1)[:, ent_idx].cpu().tolist()
        fwd_scores.extend(pf)
        rev_scores.extend(pr)
        if (i + bs) % 320 == 0 or i + bs >= len(rows):
            print(f"  nli: {min(i + bs, len(rows))}/{len(rows)}", flush=True)
    del clf
    free_gpu()
    return list(zip(fwd_scores, rev_scores))


def main():
    mined = read_jsonl(MINE_OUT / "mined.jsonl")
    smaug = {
        r["sha256"]: {"label": r["label"], "score": r["document_pct"] / 100.0}
        for r in read_jsonl(MINE_OUT / "smaug.jsonl")
    }
    print(f"Loaded {len(mined)} mined proofread candidates.", flush=True)

    unique = {r["clean_sha256"]: r["clean_text"] for r in mined}
    print(f"Scoring {len(unique)} unique texts on Open Pangram RoBERTa...", flush=True)
    rob = score_roberta(unique)

    print(f"Scoring {len(mined)} pairs on two-way DeBERTa-v3 NLI...", flush=True)
    nli_pairs = score_two_way_nli(mined)

    for r, (pf, pr) in zip(mined, nli_pairs):
        ch = r["clean_sha256"]
        r["smaug"] = smaug[ch]
        r["roberta"] = rob[ch]
        r["two_det_mean"] = round(0.5 * (r["smaug"]["score"] + r["roberta"]["score"]), 4)
        r["both_human"] = (r["smaug"]["label"] == "Human" and r["roberta"]["label"] == "Human")
        r["both_non_ai"] = (r["smaug"]["label"] != "AI" and r["roberta"]["label"] != "AI")
        r["nli_fwd"] = round(pf, 4)
        r["nli_rev"] = round(pr, 4)
        r["nli_min"] = round(min(pf, pr), 4)
        # Strict fidelity gate: judge_pass AND two-way NLI >= 0.50 (both directions entail)
        r["strict_faithful"] = bool(r["judge_pass"] and r["nli_min"] >= 0.50)

    write_jsonl(RUN_DIR / "scored_mined.jsonl", mined)

    by_id = defaultdict(list)
    for r in mined:
        by_id[r["id"]].append(r)

    sft_rows = []
    dpo_rows = []
    stats = Counter()

    for pid, cands in sorted(by_id.items()):
        # Positives: strict_faithful AND (both_human OR two_det_mean <= 0.30)
        pos_strict = [c for c in cands if c["strict_faithful"] and c["both_human"]]
        pos_soft = [c for c in cands if c["strict_faithful"] and c["two_det_mean"] <= 0.30]
        pos_pool = pos_strict or pos_soft
        if not pos_pool:
            continue
        # Pick the lowest-edit-distance positive among the top-evading faithful candidates
        best = min(pos_pool, key=lambda c: (not c["both_human"], c["two_det_mean"] + 0.25 * c["clean_wed"]))
        prompt = PROMPT_TEMPLATE.format(orig=best["orig_text"])
        sft_rows.append(
            {
                "id": pid,
                "source": best["source"],
                "prompt": prompt,
                "completion": best["clean_text"],
                "two_det_mean": best["two_det_mean"],
                "both_human": best["both_human"],
                "nli_min": best["nli_min"],
                "wed": best["clean_wed"],
            }
        )
        stats["sft_total"] += 1
        if best["both_human"]:
            stats["sft_both_human"] += 1

        # DPO Pair Type 1: Evasion negative (faithful, but stayed AI on both or two_det_mean >= 0.75)
        ev_negs = [
            c for c in cands
            if c["clean_sha256"] != best["clean_sha256"]
            and c["strict_faithful"]
            and c["two_det_mean"] >= best["two_det_mean"] + 0.40
        ]
        if ev_negs:
            neg = max(ev_negs, key=lambda c: c["two_det_mean"])
            dpo_rows.append(
                {
                    "id": pid,
                    "source": best["source"],
                    "pair_type": "evasion",
                    "prompt": prompt,
                    "chosen": best["clean_text"],
                    "rejected": neg["clean_text"],
                }
            )
            stats["dpo_evasion"] += 1

        # DPO Pair Type 2: Fidelity negative (failed meaning/NLI, especially if low detector score!)
        fid_negs = [
            c for c in cands
            if c["clean_sha256"] != best["clean_sha256"]
            and (not c["judge_pass"] or c["nli_min"] < 0.35)
        ]
        if fid_negs:
            # Prefer a tempting unfaithful rewrite (low detector score) so DPO learns not to cheat!
            neg = min(fid_negs, key=lambda c: c["two_det_mean"])
            dpo_rows.append(
                {
                    "id": pid,
                    "source": best["source"],
                    "pair_type": "fidelity",
                    "prompt": prompt,
                    "chosen": best["clean_text"],
                    "rejected": neg["clean_text"],
                }
            )
            stats["dpo_fidelity"] += 1

    rng = random.Random(20261219)
    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)
    write_jsonl(RUN_DIR / "sft_train.jsonl", sft_rows)
    write_jsonl(RUN_DIR / "dpo_train.jsonl", dpo_rows)

    summary = {
        "total_mined": len(mined),
        "unique_passages_mined": len(by_id),
        "judge_pass": sum(1 for r in mined if r["judge_pass"]),
        "nli_ge_050": sum(1 for r in mined if r["nli_min"] >= 0.50),
        "strict_faithful": sum(1 for r in mined if r["strict_faithful"]),
        "both_human_all": sum(1 for r in mined if r["both_human"]),
        "strict_faithful_both_human": sum(1 for r in mined if r["strict_faithful"] and r["both_human"]),
        "sft_count": len(sft_rows),
        "sft_both_human": stats["sft_both_human"],
        "sft_by_genre": dict(Counter(r["source"] for r in sft_rows)),
        "dpo_count": len(dpo_rows),
        "dpo_evasion": stats["dpo_evasion"],
        "dpo_fidelity": stats["dpo_fidelity"],
    }
    (RUN_DIR / "dataset_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Dataset summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
