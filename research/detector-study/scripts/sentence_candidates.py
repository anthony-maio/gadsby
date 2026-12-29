"""Build an auditable pool of train-only single-sentence reverse edits."""

import json
import random
import re
from difflib import SequenceMatcher

from open_detector_probe import VALIDATION, read
from smaug_inputs import frozen

WORK = VALIDATION.parents[3] / "runs/sentence-sft-1217"
SENT = re.compile(r"\S.*?(?:[.!?]+(?=\s|$)|\Z)", re.DOTALL)


def write(name, rows):
    path = WORK / name
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


def candidates():
    rows = list(read(VALIDATION))
    held = {r["group_id"] for r in rows if r["split"] != "train"}
    test_texts = [r["text"] for r in frozen()]
    seen = set()
    rng = random.Random(1217)
    rng.shuffle(rows)
    for r in rows:
        if r["split"] != "train" or r["editlens"]["text_type"] != "ai_edited":
            continue
        assert r["group_id"] not in held and r["provenance"]["training_allowed"]
        assert r["editlens"]["upstream_split"] == "train" and not r["provenance"]["benchmark_only"]
        src = r["reference_text"]
        refs, edits = list(SENT.finditer(src)), list(SENT.finditer(r["text"]))
        if len(refs) != len(edits) or len(refs) < 3 or len(src.split()) > 440:
            continue
        indices = list(range(len(refs)))
        rng.shuffle(indices)
        count = 0
        for i in indices:
            a, b = refs[i].span()
            before, after = edits[i].group(), refs[i].group()
            if (
                before == after
                or before in seen
                or any(s in t for s in (before, after) for t in test_texts)
            ):
                continue
            if any(
                not (7 <= len(s.split()) <= 42) or "\n" in s or '"' in s or "**" in s
                for s in (before, after)
            ):
                continue
            if re.findall(r"\d+", before) != re.findall(r"\d+", after):
                continue
            if SequenceMatcher(None, before.split(), after.split(), autojunk=False).ratio() < 0.65:
                continue
            yield {
                "group": r["group_id"],
                "source": r["id"],
                "i": i,
                "left": src[:a],
                "before": before,
                "right": src[b:],
                "after": after,
            }
            seen.add(before)
            count += 1
            if count == 4:
                break


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    pool = list(candidates())
    write("candidates.jsonl", pool)
    print(len(pool), len({r["group"] for r in pool}))
    with (WORK / "preview.txt").open("w", encoding="utf8") as out:
        for i, r in enumerate(pool):
            print(i, r["before"], "=>", r["after"], file=out)
