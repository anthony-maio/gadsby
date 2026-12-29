"""Step 0 input selection. Deterministic (seed 0).

Picks human_written and ai_generated passages from the local EditLens copy,
one per source group, balanced by genre, trimmed at sentence boundaries.
Caveat: EditLens is Pangram's own dataset, so Pangram has probably trained on
these exact texts. That makes the human/AI arms an optimistic sanity check;
the rewrite attacks produce new text and are the real test.
"""
import json, random, re, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "data/research/editlens-expanded-v02/samples.jsonl"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data"

def trim(text, lo, hi):
    sents = re.split(r'(?<=[.!?])\s+', " ".join(text.split()))
    out = []
    for s in sents:
        if len(" ".join(out + [s]).split()) > hi:
            break
        out.append(s)
    t = " ".join(out)
    return t if lo <= len(t.split()) <= hi else None

rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines()]
rng = random.Random(0)
rng.shuffle(rows)
used_groups = set()
def pick(text_type, per_source, lo, hi, tag):
    picked = []
    for source in ["amazon_reviews", "google_reviews", "news", "fineweb_edu", "reddit_writing_prompts"]:
        n = 0
        for r in rows:
            e = r["editlens"]
            if e["text_type"] != text_type or e["source"] != source or r["group_id"] in used_groups:
                continue
            t = trim(r["text"], lo, hi)
            if not t:
                continue
            used_groups.add(r["group_id"])
            picked.append({"id": f"{tag}-{source}-{n:02d}", "arm": tag, "source": source,
                           "generator": e.get("model"), "editlens_id": r["id"],
                           "group_id": r["group_id"], "text": t, "words": len(t.split())})
            n += 1
            if n == per_source:
                break
    return picked

sets = {
    "human100": pick("human_written", 8, 60, 100, "human100"),
    "ai100": pick("ai_generated", 8, 60, 100, "ai100"),
    "human200": pick("human_written", 4, 160, 200, "human200"),
    "ai200": pick("ai_generated", 4, 160, 200, "ai200"),
}
for name, items in sets.items():
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")
    ws = [x["words"] for x in items]
    print(name, len(items), "words min/max", min(ws), max(ws))
