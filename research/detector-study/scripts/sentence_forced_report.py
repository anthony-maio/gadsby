"""Validate the frozen pairs, then join full-context reviews and paired Smaug scores."""

import csv
import hashlib
import json
import random
from collections import Counter
from statistics import mean, median

from open_detector_probe import RESULTS, read
from sentence_forced import OUT, PREVIOUS, WORK, cases, check, words
from sentence_forced_view import load_cases
from smaug_setup import REV


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(rows):
    delta = [r["change_pp"] for r in rows]
    if not rows:
        return {"n": 0}
    rng = random.Random(121755)
    boot = sorted(sum(rng.choices(delta, k=len(rows))) / len(rows) for _ in range(10000))
    return {
        "n": len(rows),
        "meaning": dict(Counter(r["meaning"] for r in rows)),
        "preference": dict(Counter(r["preference"] for r in rows)),
        "preferred_passes": sum(
            r["preference"] == "better" and r["meaning"] == "pass" for r in rows
        ),
        "before_pct": mean(r["before_pct"] for r in rows),
        "after_pct": mean(r["after_pct"] for r in rows),
        "mean_change_pp": mean(delta),
        "paired_bootstrap_95_pp": [boot[249], boot[9749]],
        "median_change_pp": median(delta),
        "lower": sum(x < 0 for x in delta),
        "higher": sum(x > 0 for x in delta),
        "within_0.1_pp": sum(abs(x) < 0.1 for x in delta),
        "down_1_pp_or_more": sum(x <= -1 for x in delta),
        "up_1_pp_or_more": sum(x >= 1 for x in delta),
        "verdict_changes": sum(r["before_label"] != r["after_label"] for r in rows),
        "still_flagged": sum(r["after_flagged"] for r in rows),
    }


def labels(score):
    a, b = score["marked_interval"]
    return "|".join(
        dict.fromkeys(
            s["label"] for s in score["segments"] if max(a, s["start"]) < min(b, s["end"])
        )
    )


def main(work=WORK, out=OUT):
    run = json.loads((out / "run.json").read_text())
    assert run["attempts_sha256"] == sha(out / "attempts.jsonl")
    for name, h in run["hashes"].items():
        assert h == sha(work / (name + ".jsonl"))
    inputs = {r["key"]: r for r in cases()}
    outputs = list(read(work / "outputs.jsonl"))
    seen = Counter()
    answers = {}
    for item in read(out / "attempts.jsonl"):
        k = item["key"]
        seen[k] += 1
        assert k not in answers and item["attempt"] == seen[k]
        assert check(item, inputs[k]) == item["status"]
        if item["status"] == "edit":
            answers[k] = item["raw"].strip()
    assert len(answers) == len(outputs) == 55
    scores = {r["sha256"]: r for r in read(out / "smaug.jsonl")}
    prior = {r["sha256"]: r for r in read(RESULTS / PREVIOUS.name / "screen.jsonl")}
    assert set(prior) == set(inputs) and all(scores[h] == v for h, v in prior.items())
    assert all(r["revision"] == REV for r in scores.values())
    review = load_cases(work, out)
    votes = {}
    rows = []
    for r, j in zip(outputs, review, strict=True):
        k, h = r["key"], r["sha256"]
        assert r["id"] == j["id"] and r["after"] == answers[k] and r["attempt"] == seen[k]
        assert inputs[k].items() <= r.items()
        assert words(r["before"]) != words(r["after"])
        votes[r["blind"]] = {
            "votes": j["votes"],
            "meaning": j["meaning"],
            "preference": j["preference"],
        }
        row = {
            name: r[name]
            for name in (
                "id",
                "source",
                "generator",
                "index",
                "attempt",
                "blind",
                "before",
                "after",
            )
        }
        row.update(meaning=j["meaning"], preference=j["preference"])
        for side, key in [("before", k), ("after", h)]:
            s = scores[key]
            row[side + "_label"] = s["verdict"]
            row[side + "_pct"] = 100 * s["marked_score"]
            row[side + "_flagged"] = s["marked_flagged"]
            row[side + "_segments"] = labels(s)
            row[side + "_hash"] = key
        row["change_pp"] = row["after_pct"] - row["before_pct"]
        rows.append(row)
    with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "all": stats(rows),
        "pass": stats([r for r in rows if r["meaning"] == "pass"]),
        "first_try": stats([r for r in rows if r["attempt"] == 1]),
        "retried": stats([r for r in rows if r["attempt"] > 1]),
        "unanimous": [sum(len({v[t] for v in r["votes"]}) == 1 for r in review) for t in (0, 1)],
        "attempt_count": sum(seen.values()),
        "smaug_sha256": sha(out / "smaug.jsonl"),
        "revision": REV,
    }
    for name, data in [("reviews", votes), ("summary", report)]:
        (out / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
