"""Extract all Step 2 cross-detector winners (half_base and full_base) for strict audit and cleanup ablation.

Selects every locally-valid candidate from half_base and full_base that got:
  - >= 2 of {smaug, ouroboros, roberta} == Human, OR
  - 3 of 3 {smaug, ouroboros, roberta} != AI (all Human or Mixed).
Deduplicates by (id, sha256) and writes runs/frontier-1219/audit_pool.jsonl.
"""

import json
from collections import Counter
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
RUN_DIR = ROOT / "runs/frontier-1219"
RES_DIR = STUDY / "results/frontier-1219"


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    inputs = {r["id"]: r for r in read_jsonl(RUN_DIR / "inputs.jsonl")}
    cands = read_jsonl(RUN_DIR / "out/candidates.jsonl")
    smaug = {
        r["sha256"]: {"label": r["label"], "score": r["document_pct"] / 100.0}
        for r in read_jsonl(RUN_DIR / "out/smaug.jsonl")
    }
    local = {r["sha256"]: r for r in read_jsonl(RES_DIR / "scores.jsonl")}

    pool = []
    seen = set()
    by_arm = Counter()
    for c in cands:
        if c["arm"] not in ("half_base", "full_base") or not c.get("local_pass"):
            continue
        h = c["sha256"]
        key = (c["id"], h)
        if key in seen:
            continue
        dets = {
            "smaug": smaug[h],
            "ouroboros": local[h]["ouroboros"],
            "roberta": local[h]["roberta"],
            "desklib": local[h]["desklib"],
        }
        core = [dets[d]["label"] for d in ("smaug", "ouroboros", "roberta")]
        n_hum = sum(x == "Human" for x in core)
        n_non_ai = sum(x != "AI" for x in core)
        if n_hum >= 2 or n_non_ai == 3:
            seen.add(key)
            orig = inputs[c["id"]]
            pool.append(
                {
                    "id": c["id"],
                    "arm": c["arm"],
                    "source": orig["source"],
                    "sha256": h,
                    "word_edit_pct": round(c["word_edit_dist"] * 100.0, 1),
                    "orig_text": orig["text"],
                    "raw_text": c["text"],
                    "raw_dets": dets,
                    "raw_core_human": n_hum,
                    "raw_core_non_ai": n_non_ai,
                }
            )
            by_arm[(c["arm"], n_hum)] += 1

    out_path = RUN_DIR / "audit_pool.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in pool:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(pool)} unique cross-detector winners to {out_path}")
    for (arm, nh), cnt in sorted(by_arm.items()):
        print(f"  {arm} (core_human={nh}): {cnt}")
    passages_by_arm = {
        arm: len({r["id"] for r in pool if r["arm"] == arm})
        for arm in ("half_base", "full_base")
    }
    print("Distinct passages:", passages_by_arm)


if __name__ == "__main__":
    main()
