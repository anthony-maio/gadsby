"""Build strictly blinded, randomized A/B pairs for the Blind Gemini Craft & Fidelity Judge.

Creates:
  1. `C:/Users/Ant/.gemini/antigravity/brain/3d4b812f-2d4f-4d3d-af38-a717966d055d/scratch/blind_pairs_1227.jsonl`
     Contains ONLY `pair_id`, `genre`, `passage_a`, `passage_b` (35 shuffled pairs:
     15 `surgical` vs AI original, 15 `editorial` vs AI original, and 5 `sft17b_v2` vs AI original
     calibration controls to verify the judge catches register degradation).
  2. `runs/deslopper-pilot-1227/blind_key_1227.json`
     Secret mapping from `pair_id` -> `(passage_id, arm, orig_side, cand_side)` kept outside
     the blinded file so `blind_craft_judge` has zero access to provenance.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
RUN_DIR = ROOT / "runs/deslopper-pilot-1227"
V2_CASES = STUDY / "results/distill-v2-1224/sft_v2_cases.jsonl"
BLIND_OUT = Path(r"C:\Users\Ant\.gemini\antigravity\brain\3d4b812f-2d4f-4d3d-af38-a717966d055d\scratch\blind_pairs_1227.jsonl")

GENRE_LABELS = {
    "amazon_reviews": "Product / Media Review",
    "google_reviews": "Restaurant / Venue Review",
    "news": "News / Journalism",
    "fineweb_edu": "Expository / Educational Essay",
    "reddit_writing_prompts": "Narrative Fiction",
}


def read_jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    pilot_ai = {r["id"]: r for r in read_jsonl(RUN_DIR / "pilot15_ai.jsonl")}
    revs = {r["id"]: r for r in read_jsonl(RUN_DIR / "pilot15_revisions.jsonl")}
    v2_map = {}
    if V2_CASES.exists():
        for c in read_jsonl(V2_CASES):
            if c.get("best8") and c["best8"].get("text"):
                v2_map[c["id"]] = c["best8"]["text"]

    raw_items = []
    for pid, r in pilot_ai.items():
        rev = revs[pid]
        for arm in ("surgical", "editorial"):
            raw_items.append((pid, r["source"], arm, r["text"], rev[arm].strip()))

    # Add 5 deterministic calibration controls (1 per genre) from sft17b_v2
    seen_genres = set()
    for pid, r in pilot_ai.items():
        g = r["source"]
        if g not in seen_genres and pid in v2_map:
            seen_genres.add(g)
            raw_items.append((pid, g, "sft17b_v2_control", r["text"], v2_map[pid]))

    rng = random.Random(20261227)
    rng.shuffle(raw_items)

    blind_rows = []
    secret_key = {}
    for idx, (pid, src, arm, orig, cand) in enumerate(raw_items, 1):
        pair_id = f"pair_{idx:02d}"
        cand_is_a = rng.random() < 0.5
        if cand_is_a:
            pa, pb = cand, orig
            orig_side, cand_side = "B", "A"
        else:
            pa, pb = orig, cand
            orig_side, cand_side = "A", "B"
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
            "arm": arm,
            "orig_side": orig_side,
            "cand_side": cand_side,
        }

    BLIND_OUT.parent.mkdir(parents=True, exist_ok=True)
    with BLIND_OUT.open("w", encoding="utf-8") as f:
        for row in blind_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (RUN_DIR / "blind_key_1227.json").write_text(json.dumps(secret_key, indent=2), encoding="utf-8")
    print(f"Wrote {len(blind_rows)} blinded pairs to {BLIND_OUT} and key to {RUN_DIR / 'blind_key_1227.json'}")


if __name__ == "__main__":
    main()
