"""Join all three mandatory editor runs by the frozen passage and score identities."""

import csv
import json
from collections import Counter
from statistics import mean

from scale_bundle import OUT, WORK
from scale_screen import rows, sha
from sentence_forced import words
from sentence_reward_eval import DEST as PILOT


def read_results(directory):
    with (directory / "comparison.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    assert len({r["before_hash"] for r in records}) == len(records) == 55
    return {r["id"]: r for r in records}


def summary(data):
    items = list(data.values())
    ok = [r for r in items if r["meaning"] == "pass"]
    joint = [r for r in ok if float(r["change_pp"]) <= -0.1]
    changed = [r for r in items if r["after_label"] != "AI"]
    return {
        "meaning": Counter(r["meaning"] for r in items),
        "preference": Counter(r["preference"] for r in items),
        "labels": Counter(r["after_label"] for r in items),
        "joint": len(joint),
        "joint_no_worse": sum(r["preference"] != "worse" for r in joint),
        "changed_and_preserved": [r["id"] for r in changed if r["meaning"] == "pass"],
        "changed_to_human_and_preserved": [
            r["id"] for r in changed if r["meaning"] == "pass" and r["after_label"] == "Human"
        ],
        "marked_mean_pct": mean(float(r["after_pct"]) for r in items),
        "mean_words": mean(len(words(r["after"])) for r in items),
        "below_generation_length_floor": sum(
            len(words(r["after"])) < 0.65 * len(words(r["before"])) for r in items
        ),
        "net_drop_by_meaning_pp": {
            label: -sum(float(r["change_pp"]) for r in items if r["meaning"] == label) / len(items)
            for label in ("pass", "borderline", "fail")
        },
    }


def main():
    groups = {"pilot": PILOT, "scaled": OUT / "eval", "strict": OUT / "strict/eval"}
    data = {key: read_results(d) for key, d in groups.items()}
    seen = {}
    for d in groups.values():
        for r in rows(d / "smaug.jsonl"):
            assert seen.setdefault(r["sha256"], r) == r
    assert sha(WORK / "reserved.jsonl") == sha(WORK / "strict/reserved.jsonl")
    test = {r["group_id"] for r in rows(WORK / "reserved.jsonl")}
    for p in [WORK, WORK / "strict"]:
        train = rows(p / "pairs.jsonl")
        assert len({r["group_id"] for r in train}) == len(train)
        assert all(
            r["group_id"] not in test and min(r["gain_pp"], r["separation_pp"]) >= 0.1
            for r in train
        )
    records = []
    for key, item in data["pilot"].items():
        base = {f: item[f] for f in ("id", "source", "before", "before_pct")}
        votes = {}
        for name, arm in data.items():
            row = arm[key]
            assert row["before_hash"] == item["before_hash"] and row["before_label"] == "AI"
            labels = (row["meaning"], row["preference"])
            assert votes.setdefault(row["after_hash"], labels) == labels
            for field in (
                "after",
                "meaning",
                "preference",
                "after_pct",
                "after_label",
                "change_pp",
            ):
                base[name + "_" + field] = row[field]
        records.append(base)
    with (OUT / "all-editors.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    metrics = {name: summary(arm) for name, arm in data.items()}
    metrics["original_mean_words"] = mean(len(words(r["before"])) for r in records)
    (OUT / "all-editors.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
