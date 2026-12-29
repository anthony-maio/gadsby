"""Pick 3 (AI-edited -> human original) example pairs per genre for the
base-model few-shot prompt. Excludes every source group used in step-0 data.
Keeps pairs of similar length (ratio 0.75-1.33), both sides 40-110 words,
so the example teaches restyling rather than adding or cutting content."""
import json, random, pathlib, re
HERE = pathlib.Path(__file__).resolve().parents[1]
SRC = HERE.parents[1] / "data/research/editlens-expanded-v02/samples.jsonl"
import sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else "fewshot.jsonl"
used = {json.loads(l).get("group_id") for f in (HERE / "data").glob("*.jsonl") if f.name not in ("fewshot.jsonl", OUTNAME) for l in open(f)}
rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
random.Random(1).shuffle(rows)
out = []
for source in ["amazon_reviews", "google_reviews", "news", "fineweb_edu", "reddit_writing_prompts"]:
    n = 0
    for r in rows:
        e = r["editlens"]
        if e["text_type"] != "ai_edited" or e["source"] != source or r["group_id"] in used or not r.get("reference_text"):
            continue
        a, h = " ".join(r["text"].split()), " ".join(r["reference_text"].split())
        la, lh = len(a.split()), len(h.split())
        if not (40 <= la <= 110 and 40 <= lh <= 110 and 0.75 <= la / lh <= 1.33):
            continue
        used.add(r["group_id"])
        out.append({"source": source, "polished": a, "original": h, "group_id": r["group_id"]})
        n += 1
        if n == N:
            break
    print(source, n)
(HERE / "data" / OUTNAME).write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
