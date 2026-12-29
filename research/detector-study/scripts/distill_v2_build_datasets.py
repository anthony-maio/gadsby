"""Score v2 mined candidates locally on Open Pangram RoBERTa + two-way DeBERTa-v3 NLI
(keeping Ouroboros 100% held-out!), merge with v1 hygiene-passing candidates, and build
scaled clean SFT + 3-way (Evasion + Fidelity + Prose) DPO datasets.

Reads:
  - runs/distill-v2-1224/mine_out/mined.jsonl + smaug.jsonl
  - runs/distill-1219/scored_mined.jsonl (re-checked with prose_hygiene)

Writes to runs/distill-v2-1224/:
  - scored_mined.jsonl
  - sft_train.jsonl
  - dpo_train.jsonl
  - dataset_stats.json
"""

import gc
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

import prose_hygiene

V1_SCORED = ROOT / "runs/distill-1219/scored_mined.jsonl"
RUN_DIR = ROOT / "runs/distill-v2-1224"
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
        if i % 300 == 0 or i == len(items):
            print(f"  roberta: {i}/{len(items)}", flush=True)
    del clf
    free_gpu()
    return out


@torch.inference_mode()
def score_two_way_nli(rows: list) -> list:
    p = snap_path(NLI_REPO, NLI_REV)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(p, local_files_only=True).cuda().eval()
    bs = 16
    fwd_scores, rev_scores = [], []
    for i in range(0, len(rows), bs):
        batch = rows[i : i + bs]
        origs = [r["orig_text"] for r in batch]
        cands = [r["clean_text"] for r in batch]
        enc_f = tok(origs, cands, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pf = clf(**enc_f).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        enc_r = tok(cands, origs, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pr = clf(**enc_r).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        fwd_scores.extend(pf)
        rev_scores.extend(pr)
        if (i + bs) % 400 == 0 or i + bs >= len(rows):
            print(f"  nli: {min(i + bs, len(rows))}/{len(rows)}", flush=True)
    del clf
    free_gpu()
    return list(zip(fwd_scores, rev_scores))


def main():
    mined_v2 = read_jsonl(MINE_OUT / "mined.jsonl")
    smaug_v2 = {
        r["sha256"]: {"label": r["label"], "score": r["document_pct"] / 100.0}
        for r in read_jsonl(MINE_OUT / "smaug.jsonl")
    }
    print(f"Loaded {len(mined_v2)} v2 mined candidates.", flush=True)

    unique = {r["clean_sha256"]: r["clean_text"] for r in mined_v2}
    print(f"Scoring {len(unique)} unique v2 texts on Open Pangram RoBERTa...", flush=True)
    rob = score_roberta(unique)

    print(f"Scoring {len(mined_v2)} v2 pairs on two-way DeBERTa-v3 NLI...", flush=True)
    nli_pairs = score_two_way_nli(mined_v2)

    all_rows = []
    for r, (pf, pr) in zip(mined_v2, nli_pairs):
        ch = r["clean_sha256"]
        r["smaug"] = smaug_v2[ch]
        r["roberta"] = rob[ch]
        r["two_det_mean"] = round(0.5 * (r["smaug"]["score"] + r["roberta"]["score"]), 4)
        r["both_human"] = (r["smaug"]["label"] == "Human" and r["roberta"]["label"] == "Human")
        r["both_non_ai"] = (r["smaug"]["label"] != "AI" and r["roberta"]["label"] != "AI")
        r["nli_fwd"] = round(pf, 4)
        r["nli_rev"] = round(pr, 4)
        r["nli_min"] = round(min(pf, pr), 4)
        r["pool"] = "v2"
        # v2 strict bar: meaning_pass + surface_clean + blind prose tie/better + hygiene_pass + two-way NLI >= 0.55
        r["strict_clean"] = bool(r["judge_pass"] and r["hygiene_pass"] and r["nli_min"] >= 0.55)
        r["fidelity_fail"] = bool((not r["meaning_pass"]) or r["nli_min"] < 0.40)
        r["prose_fail"] = bool(r["meaning_pass"] and r["nli_min"] >= 0.50 and (not r["hygiene_pass"] or not r["surface_clean"] or r["prose"] == "worse"))
        all_rows.append(r)

    # Also merge v1 candidates (re-checked with prose_hygiene + stricter NLI >= 0.60)
    if V1_SCORED.exists():
        v1_rows = read_jsonl(V1_SCORED)
        print(f"Merging {len(v1_rows)} v1 scored candidates (re-checked with prose_hygiene)...", flush=True)
        for r in v1_rows:
            h_fails = prose_hygiene.check_hygiene(r["orig_text"], r["clean_text"])
            r["hygiene_fails"] = h_fails
            r["hygiene_pass"] = (len(h_fails) == 0)
            r["pool"] = "v1"
            r["strict_clean"] = bool(r["judge_pass"] and r["hygiene_pass"] and r["nli_min"] >= 0.60)
            r["fidelity_fail"] = bool((not r["judge_pass"]) or r["nli_min"] < 0.40)
            r["prose_fail"] = bool(r["judge_pass"] and r["nli_min"] >= 0.50 and not r["hygiene_pass"])
            all_rows.append(r)

    write_jsonl(RUN_DIR / "scored_mined.jsonl", all_rows)

    by_id = defaultdict(list)
    for r in all_rows:
        by_id[r["id"]].append(r)

    sft_rows = []
    dpo_rows = []
    stats = Counter()

    for pid, cands in sorted(by_id.items()):
        # Positives: strict_clean AND (both_human OR two_det_mean <= 0.30)
        pos_strict = [c for c in cands if c["strict_clean"] and c["both_human"]]
        pos_soft = [c for c in cands if c["strict_clean"] and c["two_det_mean"] <= 0.30]
        pos_pool = pos_strict or pos_soft
        if not pos_pool:
            continue
        # Prefer both_human + low detector score + LOWER edit distance!
        best = min(
            pos_pool,
            key=lambda c: (not c["both_human"], c["two_det_mean"] + 0.40 * c["clean_wed"]),
        )
        prompt = PROMPT_TEMPLATE.format(orig=best["orig_text"])
        sft_rows.append(
            {
                "id": pid,
                "source": best["source"],
                "pool": best["pool"],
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

        # DPO Pair Type 1: Evasion negative (clean faithful rewrite that stayed AI)
        ev_negs = [
            c for c in cands
            if c["clean_sha256"] != best["clean_sha256"]
            and c["strict_clean"]
            and c["two_det_mean"] >= best["two_det_mean"] + 0.35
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

        # DPO Pair Type 2: Fidelity negative (failed meaning/quantifier/NLI, preferring tempting low-detector ones)
        fid_negs = [
            c for c in cands
            if c["clean_sha256"] != best["clean_sha256"] and c["fidelity_fail"]
        ]
        if fid_negs:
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

        # DPO Pair Type 3: Prose negative (faithful but failed hygiene/prose/surface, preferring tempting low-detector ones)
        prose_negs = [
            c for c in cands
            if c["clean_sha256"] != best["clean_sha256"] and c["prose_fail"]
        ]
        if prose_negs:
            neg = min(prose_negs, key=lambda c: c["two_det_mean"])
            dpo_rows.append(
                {
                    "id": pid,
                    "source": best["source"],
                    "pair_type": "prose",
                    "prompt": prompt,
                    "chosen": best["clean_text"],
                    "rejected": neg["clean_text"],
                }
            )
            stats["dpo_prose"] += 1

    rng = random.Random(20261224)
    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)
    write_jsonl(RUN_DIR / "sft_train.jsonl", sft_rows)
    write_jsonl(RUN_DIR / "dpo_train.jsonl", dpo_rows)

    summary = {
        "total_mined_merged": len(all_rows),
        "unique_passages_mined": len(by_id),
        "strict_clean_all": sum(1 for r in all_rows if r["strict_clean"]),
        "strict_clean_both_human": sum(1 for r in all_rows if r["strict_clean"] and r["both_human"]),
        "sft_count": len(sft_rows),
        "sft_both_human": stats["sft_both_human"],
        "sft_by_genre": dict(Counter(r["source"] for r in sft_rows)),
        "sft_by_pool": dict(Counter(r["pool"] for r in sft_rows)),
        "sft_median_wed": round(float(sorted(r["wed"] for r in sft_rows)[len(sft_rows) // 2]), 4) if sft_rows else None,
        "dpo_count": len(dpo_rows),
        "dpo_evasion": stats["dpo_evasion"],
        "dpo_fidelity": stats["dpo_fidelity"],
        "dpo_prose": stats["dpo_prose"],
    }
    (RUN_DIR / "dataset_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Dataset v2 summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
