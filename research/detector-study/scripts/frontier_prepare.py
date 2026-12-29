"""Build a fresh, disjoint 60-passage evaluation set for the edit-budget frontier study.

Selects 12 passages per genre across the 5 EditLens genres (amazon_reviews,
google_reviews, news, fineweb_edu, reddit_writing_prompts), each 80-130 words
with >= 5 clean sentences, strictly disjoint from:
  - results/step2/inputs.jsonl (including the 55 dev passages)
  - runs/sentence-scale-1217/pool.jsonl (if present)
  - data/research/editlens-expanded-v02/samples.jsonl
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
OUT_DIR = ROOT / "runs/frontier-1219"

GENRES = (
    "amazon_reviews",
    "google_reviews",
    "news",
    "fineweb_edu",
    "reddit_writing_prompts",
)
PER_GENRE = 12
SEED = 20261219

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


def split_sentences(text: str):
    """Return list of (start, end, sentence_text) or None if messy."""
    if "\n" in text.strip():
        return None
    matches = list(SENT.finditer(text))
    if len(matches) < 5:
        return None
    sents = []
    for m in matches:
        s = m.group()
        if ABBR.search(s):
            return None
        if len(s.split()) < 4:
            return None
        sents.append((m.start(), m.end(), s))
    return sents


def extract_window(text: str):
    """Return a clean 80-130 word single-paragraph excerpt with >=5 sentences, or None."""
    for para in re.split(r"[\r\n]+", text):
        para = " ".join(para.split())
        if len(para.split()) < 80:
            continue
        if REFUSAL.search(para) or SKIP.search(para):
            continue
        matches = list(SENT.finditer(para))
        if len(matches) < 5:
            continue
        sizes = [len(m.group().split()) for m in matches]
        # Try contiguous sentence windows of >=5 sentences and 80-130 words
        for start in range(len(matches) - 4):
            if start and ABBR.search(matches[start - 1].group()):
                continue
            wc = 0
            for end in range(start, len(matches)):
                wc += sizes[end]
                if wc > 130:
                    break
                if wc >= 80 and (end - start + 1) >= 5:
                    sub = para[matches[start].start() : matches[end].end()]
                    if not sub[0].isupper() or sub[-1] not in ".!?":
                        continue
                    sents = split_sentences(sub)
                    if sents:
                        return sub, sents
    return None


def collect_blocked():
    blocked_grams = set()
    blocked_ids = set()
    for rel in (
        "research/detector-study/results/step2/inputs.jsonl",
        "research/detector-study/data/ai100.jsonl",
        "research/detector-study/data/ai200.jsonl",
        "research/detector-study/data/heldout_inputs.jsonl",
        "runs/sentence-scale-1217/pool.jsonl",
        "runs/sentence-scale-1217/inputs.jsonl",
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


def pick_indices(n_sents: int):
    """Deterministic sentence indices for 1-sent, 3-sent, and half budgets."""
    mid = n_sents // 2
    idx1 = [mid]
    # 3 spread-out sentences (avoiding first/last if n_sents >= 5, else spread)
    if n_sents >= 5:
        idx3 = sorted({1, mid, n_sents - 2})
        while len(idx3) < 3:
            for cand in range(n_sents):
                if cand not in idx3:
                    idx3.append(cand)
                    if len(idx3) == 3:
                        break
        idx3 = sorted(idx3)
    else:
        idx3 = list(range(min(3, n_sents)))
    # Half: alternating odd indices (or ceil(n/2) spread evenly)
    k_half = max(3, (n_sents + 1) // 2)
    idx_half = [i for i in range(n_sents) if i % 2 == 1]
    for i in range(n_sents):
        if len(idx_half) >= k_half:
            break
        if i not in idx_half:
            idx_half.append(i)
    idx_half = sorted(idx_half[:k_half])
    return {"sent1": idx1, "sent3": idx3, "half": idx_half}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blocked_grams, blocked_ids = collect_blocked()
    print(f"Loaded {len(blocked_grams)} blocked 8-grams, {len(blocked_ids)} blocked IDs.", flush=True)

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
        ext = extract_window(r["text"])
        if not ext:
            continue
        text, sents = ext
        wc = len(text.split())
        g = grams(text)
        if g & blocked_grams:
            continue
        by_genre[src].append(
            {
                "id": f"f_{src[:3]}_{tid[:8]}",
                "text_id": tid,
                "source": src,
                "generator": r["model"],
                "text": text,
                "words": wc,
                "sha256": digest(text),
                "sentences": [{"start": a, "end": b, "text": s} for a, b, s in sents],
                "budgets": pick_indices(len(sents)),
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

    out_path = OUT_DIR / "inputs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(selected)} fresh passages to {out_path}", flush=True)


if __name__ == "__main__":
    main()
