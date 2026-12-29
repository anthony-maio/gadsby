"""Lock the sequential decisions and send only new complete passages to fresh raters."""

import random
from collections import Counter

from adaptive_gate import FLOORS, SEED, decide, load_scores, proposal
from adaptive_pool import FIXED, PREVIOUS, WORK, compose
from choice_select import digest, rows, save


def records():
    previous = rows(PREVIOUS / "cases.jsonl")
    pool = rows(WORK / "pool.jsonl")
    choices = rows(WORK / "accepted3.jsonl")
    by = load_scores(3)
    for c, old, state in zip(pool, previous, choices, strict=True):
        assert c["id"] == old["id"] == state["id"]
        r = {"id": c["id"], "source": c["source"]}
        for key in FIXED:
            v = old[key]
            assert v["hash"] == digest(v["text"])
            raw = by[v["hash"]]
            assert v["label"] == raw["verdict"] and v["document_pct"] == 100 * raw["document_score"]
            r[key] = dict(v, changed_slots=list(range(1, v["count"] + 1)))
        for k, threshold in FLOORS.items():
            picks = state[k]["picks"]
            steps = state[k]["steps"]
            assert len(steps) == len(picks) == 3
            rolling = [0] * 3
            for j, t in enumerate(steps):
                pre = digest(compose(c, rolling)["text"])
                assert t["parent"] == pre and t["slot"] == j + 1
                assert (
                    t["accepted"] == bool(picks[j])
                    and t["before_pct"] == 100 * by[pre]["document_score"]
                )
                rolling[j] = picks[j]
                h = digest(compose(c, rolling)["text"])
                assert t["hash"] == h and t["after_pct"] == 100 * by[h]["document_score"]
                if t["accepted"]:
                    delta = t["before_pct"] - t["after_pct"]
                    assert delta > 0 and delta >= threshold
                else:
                    assert h == pre
            doc = compose(c, picks)
            h = digest(doc["text"])
            raw = by[h]
            slots = [i for i, p in enumerate(picks, 1) if p]
            drop = r["original"]["document_pct"] - 100 * raw["document_score"]
            assert (drop > 0) == bool(slots)
            v = {
                **doc,
                "hash": h,
                "changed_slots": slots,
                "count": len(slots),
                "screened": bool(slots),
                "label": raw["verdict"],
                "document_pct": 100 * raw["document_score"],
                "scores": [100 * q for q in raw["scores"]],
                "flagged": raw["flagged"],
                "steps": steps,
                "drop_pp": drop,
                "changed": raw["verdict"] != r["original"]["label"],
                "blind": digest("multi-review:" + h)[:12],
            }
            r[k] = v
        yield r


def packet():
    for stage in (1, 2, 3):
        proposal(stage)
        decide(stage)
    locked = list(records())
    known = {r[k]["hash"] for r in locked for k in FIXED}
    fresh = {}
    for r in locked:
        for k in FLOORS:
            v = r[k]
            if v["hash"] in known:
                continue
            item = {"blind": v["blind"], "before": r["original"]["text"], "after": v["text"]}
            assert fresh.setdefault(v["blind"], item) == item
    reviews = list(fresh.values())
    random.Random(SEED + 40).shuffle(reviews)
    save(WORK / "locked.jsonl", locked)
    save(WORK / "review.jsonl", reviews)
    for k in FLOORS:
        print(k, Counter(r[k]["count"] for r in locked), Counter(r[k]["label"] for r in locked))
    print("Fresh blind packet", len(reviews))


if __name__ == "__main__":
    packet()
