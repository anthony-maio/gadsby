"""Verify eight candidates per location and shuffle extra edits for independent screens."""

import json
import random
from collections import Counter, defaultdict

from choice_select import WEIGHT_HASH, check, digest, passage, rows, save, sha, words
from multi_bundle import OUT, WORK

SEED = 1812553


def extras():
    cs = rows(WORK / "extra.jsonl")
    by = {c["key"]: c for c in cs}
    assert len(by) == 110
    meta = json.loads((OUT / "finished.json").read_bytes())
    assert meta["attempts_sha256"] == sha(WORK / "finished.jsonl")
    assert meta["prior_sha256"] == sha(WORK / "attempts.jsonl")
    assert rows(WORK / "finished.jsonl")[: meta["prior_draws"]] == rows(WORK / "attempts.jsonl")
    assert meta["resume_sha256"] == sha(__file__.replace("prepare", "finish"))
    assert meta["cases_sha256"] == sha(WORK / "extra.jsonl")
    assert meta["adapter_sha256"] == WEIGHT_HASH and not meta["merged"]
    assert meta["wrapper_sha256"] == sha(__file__.replace("prepare", "generate"))
    assert meta["target"] == 8 and meta["complete"] and meta["unique"] == 880
    seen = defaultdict(set)
    draw = Counter()
    vs = defaultdict(list)
    for t in rows(WORK / "finished.jsonl"):
        k = t["key"]
        draw[k] += 1
        assert draw[k] == t["draw"] and check(t, by[k]) == t["status"]
        s = t["raw"].strip()
        norm = tuple(words(s))
        assert t["unique"] == (t["status"] == "edit" and norm not in seen[k])
        if t["unique"]:
            seen[k].add(norm)
            h = digest(passage(by[k], s)["text"])
            vs[k].append({"draw": draw[k], "after": s, "hash": h})
    assert dict(draw) == meta["draws_by_key"] and all(len(vs[k]) == 8 for k in by)
    return cs, vs


def prepare():
    cs, vs = extras()
    batch = []
    docs = {}
    for c in cs:
        for v in vs[c["key"]]:
            docs[v["hash"]] = passage(c, v["after"])
        batch.append(
            {
                "id": digest("screen:" + c["key"])[:10],
                **{k: c[k] for k in ("left", "before", "right")},
                "options": [v["after"] for v in vs[c["key"]]],
            }
        )
    assert len(docs) == 880
    save(WORK / "rank.jsonl", list(docs.values()))
    for index, review in enumerate(("a", "b", "p")):
        rng = random.Random(SEED + index)
        items = []
        for d in batch:
            opts = d["options"].copy()
            rng.shuffle(opts)
            items.append({**d, "options": opts})
        rng.shuffle(items)
        for j in range(3):
            save(WORK / f"{review}{j}.jsonl", items[j::3])


if __name__ == "__main__":
    prepare()
