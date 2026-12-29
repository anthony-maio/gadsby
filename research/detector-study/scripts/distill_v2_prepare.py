"""Build a 1,200-passage fresh training expansion (240/genre) disjoint from v1 train and all eval sets.

Strictly disjoint from:
  - runs/frontier-1219/inputs.jsonl (60 frozen held-out passages)
  - runs/distill-1219/train_inputs.jsonl (400 v1 training passages)
  - research/detector-study/results/step2/inputs.jsonl
  - research/detector-study/data/ai100.jsonl, ai200.jsonl, heldout_inputs.jsonl
  - data/research/editlens-expanded-v02/samples.jsonl

Writes runs/distill-v2-1224/new_inputs.jsonl.
"""

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
UPSTREAM = ROOT / "data/research/editlens_iclr/data/train-00000-of-00001.parquet"
VALIDATION = ROOT / "data/research/editlens-expanded-v02/samples.jsonl"
OUT_DIR = ROOT / "runs/distill-v2-1224"

GENRES = (
    "amazon_reviews",
    "google_reviews",
    "news",
    "fineweb_edu",
    "reddit_writing_prompts",
)
PER_GENRE = 240
SEED = 20261224

SENT = re.compile(r"\S.*?(?:[.!?]+(?=\s|$)|\Z)", re.DOTALL)
REFUSAL = re.compile(
    r"\bas an? (?:ai|language model)|\b(?:i cannot|i can['\u2019]t|i am unable to) "
    r"(?:generate|create|write|assist|help|provide|comply)|"
    r"^(?:sure[,!]|certainly[,!]|here['\u2019]s (?:an?|the) |title:)",
    re.IGNORECASE,
)
SKIP = re.compile(
    r"[@<>*#\[\]\x00-\x1f]|https?://|www\.|\.{2,}|\u2026|"
    r"[\u3040-\u30ff\u4e00-\u9fff\U0001f000-\U0001ffff]",
    re.IGNORECASE,
)
ABBR = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Mx|Dr|Prof|St|Sr|Jr|Rev|Gen|Gov|Sen|Rep|Lt|Sgt|Capt|"
    r"Corp|Inc|Ltd|Co|No|Dept|Vol|etc|vs|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
    re.IGNORECASE,
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def grams(text: str):
    toks = re.findall(r"\w+", text.casefold())
    return {tuple(toks[i : i + 8]) for i in range(max(0, len(toks) - 7))}


def extract_window(text: str):
    for para in re.split(r"[\r\n]+", text):
        para = " ".join(para.split())
        if len(para.split()) < 75:
            continue
        if REFUSAL.search(para) or SKIP.search(para):
            continue
        matches = list(SENT.finditer(para))
        if len(matches) < 4:
            continue
        sizes = [len(m.group().split()) for m in matches]
        for start in range(len(matches) - 3):
            if start and ABBR.search(matches[start - 1].group()):
                continue
            wc = 0
            for end in range(start, len(matches)):
                wc += sizes[end]
                if wc > 130:
                    break
                if wc >= 75 and (end - start + 1) >= 4:
                    sub = para[matches[start].start() : matches[end].end()]
                    if not sub[0].isupper() or sub[-1] not in ".!?":
                        continue
                    if any(ABBR.search(m.group()) for m in matches[start : end + 1]):
                        continue
                    return sub
    return None


def collect_blocked():
    blocked_grams = set()
    blocked_ids = set()
    for rel in (
        "runs/frontier-1219/inputs.jsonl",
        "runs/distill-1219/train_inputs.jsonl",
        "research/detector-study/results/step2/inputs.jsonl",
        "research/detector-study/data/ai100.jsonl",
        "research/detector-study/data/ai200.jsonl",
        "research/detector-study/data/heldout_inputs.jsonl",
    ):
        p = ROOT / rel
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                t = r.get("text") or ""
                if t:
                    blocked_grams.update(grams(t))
                for k in ("id", "text_id", "group_id"):
                    if k in r and r[k]:
                        blocked_ids.add(str(r[k]))
    if VALIDATION.exists():
        with VALIDATION.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                for k in ("id", "group_id"):
                    if k in r and r[k]:
                        blocked_ids.add(str(r[k]))
                if r.get("text"):
                    blocked_grams.update(grams(r["text"]))
    return blocked_grams, blocked_ids


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blocked_grams, blocked_ids = collect_blocked()
    print(f"Blocked {len(blocked_grams)} 8-grams, {len(blocked_ids)} IDs.", flush=True)

    table = pq.read_table(
        UPSTREAM,
        filters=[("split", "=", "train"), ("text_type", "=", "ai_generated")],
        columns=["text_id", "source", "text", "model"],
    )
    by_genre = defaultdict(list)
    for r in table.to_pylist():
        src = r["source"]
        if src not in GENRES:
            continue
        tid = str(r["text_id"])
        if tid in blocked_ids or ("editlens-" + tid) in blocked_ids:
            continue
        sub = extract_window(r["text"])
        if not sub:
            continue
        g = grams(sub)
        if g & blocked_grams:
            continue
        by_genre[src].append(
            {
                "id": f"v2_{src[:3]}_{tid[:8]}",
                "text_id": tid,
                "source": src,
                "generator": r["model"],
                "text": sub,
                "words": len(sub.split()),
                "sha256": digest(sub),
            }
        )

    rng = random.Random(SEED)
    selected = []
    seen_grams = set()
    for src in GENRES:
        cands = by_genre[src]
        rng.shuffle(cands)
        chosen = []
        for c in cands:
            g = grams(c["text"])
            if g & seen_grams:
                continue
            seen_grams.update(g)
            chosen.append(c)
            if len(chosen) >= PER_GENRE:
                break
        print(f"  {src}: {len(cands)} eligible -> selected {len(chosen)}", flush=True)
        selected.extend(chosen)

    out_path = OUT_DIR / "new_inputs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(selected)} new training passages to {out_path}", flush=True)


if __name__ == "__main__":
    main()
