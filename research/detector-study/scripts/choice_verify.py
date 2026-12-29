"""Check the frozen selections against a second full-document Smaug pass on Colab."""

import json
from collections import Counter
from statistics import mean, median

from choice_select import OUT, PILOT, PILOT_OUT, REV, WORK, digest, rows, scores, sha


def colab(name, documents):
    output = OUT / f"{name}-scores.jsonl"
    docs = rows(documents)
    assert f"DONE {len(docs)} {sha(output)}" in (WORK / f"{name}.log").read_text(encoding="utf8")
    result = {}
    for d, t in zip(docs, rows(output), strict=True):
        h = digest(d["text"])
        assert h == t["sha256"] and h not in result and t["revision"] == REV
        assert not t["short"] and not t["truncated"] and 0 <= t["marked_score"] <= 1
        result[h] = t
    return result


def discrepancy(one, other):
    assert all(one[h]["marked_interval"] == other[h]["marked_interval"] for h in one)
    gaps = [100 * abs(r["marked_score"] - other[h]["marked_score"]) for h, r in one.items()]
    return {
        "n": len(gaps),
        "exact_marked": gaps.count(0),
        "mean_abs_pp": mean(gaps),
        "max_abs_pp": max(gaps),
        "at_least_0.10_pp": sum(d >= 0.1 for d in gaps),
        "different_labels": sum(r["verdict"] != other[h]["verdict"] for h, r in one.items()),
    }


def analyze(s, by, ratings):
    def score(h):
        return by[h]["marked_score"] * 100

    def arm_hash(r, arm):
        return r["arms"][arm]["hash"] if r["arms"][arm] else r["key"]

    result = {"original": mean(score(r["key"]) for r in s)}
    for arm in ["first", "best"]:
        chosen = [r for r in s if r["arms"][arm]]
        a = {
            "edits": len(chosen),
            "mean_full": mean(score(arm_hash(r, arm)) for r in s),
            "mean_edited": mean(score(arm_hash(r, arm)) for r in chosen),
            "verdicts_full": Counter(by[arm_hash(r, arm)]["verdict"] for r in s),
            "flagged_edits": sum(by[arm_hash(r, arm)]["marked_flagged"] for r in chosen),
        }
        if ratings:
            approved = []
            for r in chosen:
                v = ratings[r["id"]][arm]
                assert v["hash"] == arm_hash(r, arm)
                if v["meaning"] == "pass" and v["preference"] != "worse":
                    approved.append((r["id"], score(r["key"]) - score(v["hash"])))
            a["qualifying_ids"] = [k for k, drop in approved if drop >= 0.10]
            a["qualifying_by_threshold_pp"] = {
                str(t): sum(drop >= t for _, drop in approved) for t in [0.1, 0.5, 1, 5]
            }
        result[arm] = a
    deltas = [
        score(arm_hash(r, "best")) - score(arm_hash(r, "first")) for r in s if r["arms"]["best"]
    ]
    result["paired"] = {
        "n": len(deltas),
        "mean": mean(deltas),
        "median": median(deltas),
        "lower_by_0.10": sum(d <= -0.10 for d in deltas),
        "higher_by_0.10": sum(d >= 0.10 for d in deltas),
    }
    return result


def main():
    local = scores()
    s = rows(WORK / "selection.jsonl")
    assert (
        sha(WORK / "selection.jsonl")
        == "a6c8e097bddd2e5411f61f7a20bdbf5d1d873b7f54d2f1b3d74b70a79937fd06"
    )
    first = colab("checkpilot", PILOT / "docs.jsonl")
    best = colab("checkbest", WORK / "checkbest.jsonl")
    assert set(first) == {r["key"] for r in s} | {r["arms"]["first"]["hash"] for r in s}
    assert set(best) == {r["arms"]["best"]["hash"] for r in s if r["arms"]["best"]}
    assert all(best[h] == first[h] for h in set(best) & set(first))
    saved = {r["sha256"]: r for r in rows(PILOT_OUT / "smaug.jsonl")}
    cases = OUT / "cases.jsonl"
    ratings = {d["id"]: d for d in rows(cases)} if cases.exists() else {}
    verification = {
        "sha256": {f.name: sha(f) for f in sorted(OUT.glob("check*-scores.jsonl"))},
        "archive_to_local": discrepancy(saved, local),
        "archive_to_colab": discrepancy(saved, first),
        "local_to_colab_baseline": discrepancy(first, local),
        "local_to_colab_selected": discrepancy(best, local),
        "local": analyze(s, local, ratings),
        "colab": analyze(s, first | best, ratings),
    }
    if ratings:
        for k in ("first", "best"):
            a, b = (set(verification[g][k]["qualifying_ids"]) for g in ("local", "colab"))
            assert a == {i for i, d in ratings.items() if d[k] and d[k]["qualified"]}
            verification[k + "_qualified_on_both"] = sorted(a & b)
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
