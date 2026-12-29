"""Construct round two inputs without using any post-edit outcomes."""

import hashlib
import json
import random
import re
import sys
from collections import Counter

from open_detector_probe import RESULTS, digest, read
from sentence_candidates import SENT
from sentence_candidates import WORK as OLD

sys.path.insert(0, str(RESULTS.parents[2]))
from detect.pangram_client import _load_cache

WORK = OLD.parent / "sentence-r2-1217"
OUT = RESULTS / WORK.name
PARENT = "93ee63f0f955149a81bd6b79585ea23e75d47ccd99b2cc2b5f2bf16e7f173e25"
# Re-read round one pairs against the corresponding source. Exclude semantic
# ambiguity or unsupported detail in either side, then incomplete/multi spans.
EXCLUDE = {
    21,
    35,
    36,
    38,
    47,
    48,
    49,
    53,
    80,
    83,
    84,
    86,
    106,
    108,
    109,
    132,
    140,
    169,
    171,
    172,
    178,
    197,
    222,
    233,
    237,
    238,
    239,
    240,
    242,
    243,
    244,
    249,
    250,
    251,
    268,
    271,
    301,
    303,
    313,
    339,
    368,
    369,
    10,
    126,
    164,
    177,
    179,
    200,
    205,
    216,
    217,
    315,
    374,
}


def write(name, rows):
    path = WORK / name
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Different content for {path}")
    path.write_bytes(data)
    print(path.name, len(rows), hashlib.sha256(data).hexdigest())


def train():
    prior = OLD / "gadsby-1.7b-sentence-lora" / "adapter_model.safetensors"
    assert hashlib.sha256(prior.read_bytes()).hexdigest() == PARENT
    rows = []
    for row in read(OLD / "train.jsonl"):
        if row["id"] in EXCLUDE:
            continue
        rows.append(row)
        if row["target"] != "KEEP":
            a, rest = row["marked"].split("<edit>")
            _, b = rest.split("</edit>")
            rows.append(
                {
                    "id": f"keep-{row['id']}",
                    "marked": a + "<edit>" + row["target"] + "</edit>" + b,
                    "target": "KEEP",
                }
            )
    assert len(rows) == len({r["marked"] for r in rows}) == 428
    assert sum(r["target"] == "KEEP" for r in rows) == 252
    random.Random(17122).shuffle(rows)
    write("train.jsonl", rows)


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cache = _load_cache()
    candidates = []
    docs = []
    seen = set()
    for r in read(RESULTS / "step2/heldout_inputs_scored.jsonl"):
        t = r["text"]
        key = digest(t)
        saved = cache[key]
        assert saved["text"] == t and saved["stage"] == "STAGE_SUCCESS"
        assert saved["version"] == r["version"] == "4.1"
        assert saved["prediction_short"] == r["label"] == "AI"
        assert saved["fraction_ai"] == r["fraction_ai"]
        assert r["split"] == "heldout" and key not in seen
        seen.add(key)
        if len(t.split()) < 80:
            continue
        options = [
            (digest(f"{key}:{i}"), i, m)
            for i, m in list(enumerate(SENT.finditer(t)))[1:-1]
            if 8 <= len(m.group().split()) <= 40
            and not re.search(r'["\n\u201c\u201d]|\*\*', m.group())
        ]
        _, i, m = min(options)
        a, b = m.span()
        candidates.append(
            {
                "key": key,
                "id": r["id"],
                "source": r["source"],
                "generator": r["generator"],
                "cohort": "generated",
                "left": t[:a],
                "before": t[a:b],
                "right": t[b:],
                "index": i,
            }
        )
        docs.append({"text": t, "interval": [a, b]})
    assert len(seen) == 100 and len(candidates) == 55
    train()
    write("positions.jsonl", candidates)
    write("originals.jsonl", docs)
    print(Counter(r["source"] for r in candidates))


def freeze():
    scores = {r["sha256"]: r for r in read(OUT / "screen.jsonl")}
    init = list(read(WORK / "positions.jsonl"))
    assert {r["key"] for r in init} == set(scores)
    cases = [
        r
        for r in init
        if scores[r["key"]]["verdict"] == "AI"
        and not scores[r["key"]]["short"]
        and not scores[r["key"]]["truncated"]
    ]
    assert cases
    print(Counter(r["verdict"] for r in scores.values()), Counter(r["source"] for r in cases))
    cases.extend(r for r in read(OLD / "key.jsonl") if r["cohort"] == "control")
    prompts = []
    prior = list(read(OLD / "train.jsonl"))
    corpus = "\n".join(r["marked"] + "\n" + r["target"] for r in prior).casefold()
    for r in cases:
        assert digest(r["left"] + r["before"] + r["right"]) == r["key"]
        assert r["before"].casefold() not in corpus
        prompts.append(
            {"key": r["key"], "marked": r["left"] + "<edit>" + r["before"] + "</edit>" + r["right"]}
        )
    assert len({r["key"] for r in cases}) == len(cases)
    write("key.jsonl", cases)
    write("eval.jsonl", prompts)
    write(
        OUT / "selection.jsonl",
        [
            {k: v for k, v in r.items() if k not in ("left", "right", "before")}
            | {
                "included": r in cases,
                "pangram": "AI",
                "version": "4.1",
                "smaug": scores[r["key"]]["verdict"],
            }
            for r in init
        ],
    )


if __name__ == "__main__":
    {"prepare": prepare, "freeze": freeze}[sys.argv[1]]()
