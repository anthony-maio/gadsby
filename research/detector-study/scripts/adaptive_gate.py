"""Read cached full-text scores one step at a time. No search ahead or forced edits."""

import json
import random
import sys
from collections import Counter

from adaptive_pool import OUT, PREVIOUS, WORK, compose
from choice_select import REV, digest, rows, save, sha

FLOORS = {"adaptive": 0, "tenth": 0.10}
SEED = 1812557


def load_scores(stage):
    n = json.loads((WORK / "cuts.json").read_bytes())[stage]
    docs = rows(WORK / "docs.jsonl")[:n]
    final = OUT / "scores.jsonl"
    if final.is_file() and len(final.read_bytes().splitlines()) == 2453:
        saved = rows(final)
        if stage == 3:
            assert f"DONE 2453 {sha(final)}" in (WORK / "scores.log").read_text(encoding="utf8")
        saved = saved[:n]
        if (WORK / f"partial{stage}.jsonl").exists():
            assert saved == rows(WORK / f"partial{stage}.jsonl")
    else:
        saved = rows(WORK / f"partial{stage}.jsonl")
    assert len(saved) == n
    scores = {}
    for d, r in zip(docs, saved, strict=True):
        h = digest(d["text"])
        assert h == r["sha256"] and h not in scores and r["revision"] == REV
        assert not r["short"] and not r["truncated"] and 0 <= r["document_score"] <= 1
        scores[h] = r
    prior = rows(PREVIOUS / "final-scores.jsonl")
    assert len(prior) == 220 and all(x["sha256"] in scores for x in prior)
    print("Exact fixed replays", sum(scores[x["sha256"]] == x for x in prior))
    assert all(scores[x["sha256"]]["verdict"] == x["verdict"] for x in prior)
    return scores


def proposal(stage):
    by = load_scores(stage)
    pool = rows(WORK / "pool.jsonl")
    i = stage - 1
    if i:
        states = rows(WORK / f"accepted{i}.jsonl")
    else:
        states = [
            {"id": c["id"], **{k: {"picks": [0, 0, 0], "steps": []} for k in FLOORS}} for c in pool
        ]
    ledger = []
    packet = {}
    for c, state in zip(pool, states, strict=True):
        assert c["id"] == state["id"]
        for policy, minimum in FLOORS.items():
            prev = state[policy]
            picks = prev["picks"]
            assert not any(picks[i:]) and len(prev["steps"]) == i
            current = compose(c, picks)
            parent = digest(current["text"])
            start = by[parent]["document_score"] * 100
            options = c["options"][i]
            down = []
            all_scores = []
            for j, v in enumerate(options, 1):
                trial = picks.copy()
                trial[i] = j
                doc = compose(c, trial)
                h = digest(doc["text"])
                pct = by[h]["document_score"] * 100
                all_scores.append(pct)
                if pct >= start or start - pct < minimum:
                    continue
                identity = digest("adaptive:" + parent + ":" + h)[:14]
                a, b = current["intervals"][i]
                assert current["text"][:a] + v["after"] + current["text"][b:] == doc["text"]
                review = {
                    "id": identity,
                    "original": c["original"]["text"],
                    "left": current["text"][:a],
                    "before": current["text"][a:b],
                    "right": current["text"][b:],
                    "after": v["after"],
                }
                assert packet.setdefault(identity, review) == review
                down.append(
                    {
                        "id": identity,
                        "choice": j,
                        "hash": h,
                        "pct": pct,
                        "draw": v["draw"],
                        "grade": v["grade"],
                    }
                )
            ledger.append(
                {
                    "id": c["id"],
                    "policy": policy,
                    "state": prev,
                    "slot": stage,
                    "parent": parent,
                    "before_pct": start,
                    "all_pct": all_scores,
                    "lowering": down,
                }
            )
    save(WORK / f"ledger{stage}.jsonl", ledger)
    items = list(packet.values())
    random.Random(SEED + stage).shuffle(items)
    save(WORK / f"screen{stage}.jsonl", items)
    print("Blind comparisons", len(items))


def decide(stage):
    ledger = rows(WORK / f"ledger{stage}.jsonl")
    ids = {d["id"] for d in rows(WORK / f"screen{stage}.jsonl")}
    judges = []
    for j in "ab":
        votes = json.loads((WORK / f"screen{stage}{j}.json").read_text(encoding="utf-8-sig"))
        assert ids == set(votes) and all(s in ("P", "W", "M", "U") for s in votes.values())
        judges.append(votes)
    states = {}
    for r in ledger:
        c = states.setdefault(r["id"], {"id": r["id"]})
        policy = r["policy"]
        assert policy not in c
        grade = lambda v: "".join(j[v["id"]] for j in judges)
        valid = [v for v in r["lowering"] if grade(v) == "PP"]
        chosen = min(valid, key=lambda v: (v["pct"], v["grade"] != "PPB", v["draw"]), default=None)
        reason = (
            "Passed both reviews"
            if chosen
            else (
                "No candidate cleared the initial checks"
                if not r["all_pct"]
                else "No score decrease met the threshold"
                if not r["lowering"]
                else "No lower-scoring edit passed both reviews"
            )
        )
        step = {
            "slot": stage,
            "eligible": len(r["all_pct"]),
            "lower": len(r["lowering"]),
            "passed": len(valid),
            "accepted": bool(chosen),
            "reason": reason,
            "before_pct": r["before_pct"],
            "after_pct": chosen["pct"] if chosen else r["before_pct"],
            "parent": r["parent"],
            "hash": chosen["hash"] if chosen else r["parent"],
            "vote_id": chosen["id"] if chosen else None,
        }
        active = r["state"]
        if chosen:
            active["picks"][stage - 1] = chosen["choice"]
        active["steps"].append(step)
        c[policy] = active
    assert len(states) == 55
    save(WORK / f"accepted{stage}.jsonl", list(states.values()))
    for name in FLOORS:
        print(name, Counter(r[name]["steps"][-1]["reason"] for r in states.values()))


if __name__ == "__main__":
    {"prepare": proposal, "lock": decide}[sys.argv[1]](int(sys.argv[2]))
