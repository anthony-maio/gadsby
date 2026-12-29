"""Blind any extra changed verdicts after the two policies have been frozen."""

import random
from itertools import product

from adaptive_gate import SEED, load_scores
from adaptive_pool import FIXED, WORK, compose
from choice_select import digest, rows, save


def supplement():
    by = load_scores(3)
    locked = rows(WORK / "locked.jsonl")
    known = {r[k]["hash"] for r in locked for k in FIXED}
    items = {d["blind"]: d for d in rows(WORK / "review.jsonl")}
    others = []
    tested = set()
    for c in rows(WORK / "pool.jsonl"):
        for p in product(*(range(len(v) + 1) for v in c["options"])):
            doc = compose(c, p)
            h = digest(doc["text"])
            assert h not in tested
            tested.add(h)
            raw = by[h]
            if raw["verdict"] == "AI":
                continue
            blind = digest("multi-review:" + h)[:12]
            if h not in known:
                q = {"blind": blind, "before": c["original"]["text"], "after": doc["text"]}
                assert items.setdefault(blind, q) == q
            trace = []
            for k in range(4):
                sample = compose(c, p[:k] + (0,) * (3 - k))
                trace.append(100 * by[digest(sample["text"])]["document_score"])
            others.append(
                {
                    "id": c["id"],
                    "choices": p,
                    "hash": h,
                    "blind": blind,
                    "label": raw["verdict"],
                    "trace": trace,
                    "strict_decrease": all(
                        not pick or trace[i + 1] < trace[i] for i, pick in enumerate(p)
                    ),
                }
            )
    assert len(tested) == 2406 and tested | known == by.keys()
    save(WORK / "diagnostic.jsonl", others)
    packet = list(items.values())
    random.Random(SEED + 80).shuffle(packet)
    save(WORK / "blind.jsonl", packet)


if __name__ == "__main__":
    supplement()
