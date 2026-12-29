"""Verify the four model runs and print the counts behind RESULTS.md."""

import math
from collections import Counter, defaultdict
from statistics import mean

from open_detector_probe import MODELS, RESULTS, digest, read, samples


def summarize():
    folder = RESULTS / "open-probe"
    cases = list(samples())
    assert Counter(r["cohort"] for r in cases) == {
        "pure": 260,
        "rewrites": 274,
        "control": 32,
        "insert": 32,
    }
    originals = {digest(r["text"]) for r in cases if r["cohort"] == "pure"}
    agree = defaultdict(list)
    for model, (repo, revision) in MODELS.items():
        results = list(read(folder / (model + ".jsonl")))
        for row, source in zip(results, cases, strict=True):
            assert row["model"] == repo and row["revision"] == revision
            assert row["sha256"] == digest(source["text"])
            assert all(row[k] == v for k, v in source.items() if k != "text")
            assert row["label"] in ("AI", "Mixed", "Human") and 0 <= row["score"] <= 1
            if model == "ouroboros":
                pos = 0
                for a, b, label in row["spans"]:
                    assert pos == a and a < b <= row["chars"]
                    pos = b
                assert pos == row["chars"]
        pure = [r for r in results if r["cohort"] == "pure"]
        rewrites = [r for r in results if r["cohort"] == "rewrites"]
        assert len({r["sha256"] for r in rewrites}) == 274
        assert len({r["group"] for r in rewrites}) == 82
        assert all(r["truth"] == r["pangram"] for r in pure)
        exact = [r for r in rewrites if r["label"] == r["pangram"]]
        groups = defaultdict(list)
        for r in rewrites:
            groups[r["group"]].append(r["label"] == r["pangram"])
            agree[r["id"]].append(r["label"])
        print(model)
        print("Pure", Counter((r["truth"], r["label"]) for r in pure))
        print("Rewrites", Counter((r["pangram"], r["label"]) for r in rewrites))
        print(
            "Agreement",
            len(exact),
            "source average",
            mean(map(mean, groups.values())),
            "changed",
            sum(r["sha256"] not in originals for r in exact),
            "of",
            sum(r["sha256"] not in originals for r in rewrites),
        )
        print("Truncated", Counter(r["cohort"] for r in results if r.get("truncated")))
        control = {r["id"]: r for r in results if r["cohort"] == "control"}
        inserts = [r for r in results if r["cohort"] == "insert"]
        print("Transitions", Counter((control[r["id"]]["label"], r["label"]) for r in inserts))
        print("Higher score", sum(r["score"] > control[r["id"]]["score"] for r in inserts))
        uncut = [
            r for r in inserts if not (r.get("truncated") or control[r["id"]].get("truncated"))
        ]
        print(
            "Higher score with full context",
            sum(r["score"] > control[r["id"]]["score"] for r in uncut),
            "of",
            len(uncut),
        )
        if model == "ouroboros":
            print(
                "Control false spans",
                sum(any(s[2] != "human" for s in r["spans"]) for r in control.values()),
            )
            for r in inserts:
                lo, hi = r["interval"]
                flagged = [(a, b) for a, b, name in r["spans"] if name != "human"]
                if flagged:
                    print("Insert", r["id"], "target", lo, hi, "flagged", flagged)
    indices = [list(MODELS).index(key) for key in ("ouroboros", "roberta")]
    matching = {}
    for rid, labels in agree.items():
        x, y = (labels[i] for i in indices)
        if x == y:
            matching[rid] = x
    print(
        "Ouroboros + RoBERTa",
        len(matching),
        "matching",
        sum(matching.get(r["id"]) == r["pangram"] for r in rewrites),
    )
    for n in (3, 4):
        votes = {k: Counter(v).most_common(1)[0] for k, v in agree.items()}
        rows = [r for r in rewrites if votes[r["id"]][1] >= n]
        print(
            "By vote and reference label", Counter((votes[r["id"]][0], r["pangram"]) for r in rows)
        )
        print(
            n, "votes", len(rows), "matching", sum(votes[r["id"]][0] == r["pangram"] for r in rows)
        )
    ranks = list(read(folder / "sentences.jsonl"))
    assert len(ranks) == 32 and {r["id"] for r in ranks} == {r["id"] for r in inserts}
    hits = [r for r in ranks if r["scores"].index(max(r["scores"])) == r["target"]]
    assert all(all(math.isfinite(s) for s in r["scores"]) for r in ranks)
    print(
        "Top sentence",
        len(hits),
        "uniform random expected",
        sum(1 / len(r["scores"]) for r in ranks),
        "middle",
        sum(r["target"] == len(r["scores"]) // 2 for r in ranks),
    )


if __name__ == "__main__":
    summarize()
