"""Additional agreement check on training groups, prompted by the blind spot audit."""

import csv
import json
import random
import sys
from collections import Counter

from scale_bundle import OUT, WORK
from scale_screen import rows, save, sha

STRICT = WORK / "strict"
DEST = OUT / "strict"
SEED = 121751


def review(fit=False):
    STRICT.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    seen = {x["key"] for x in rows(WORK / "spot-map.jsonl")}
    groups = {r["group_id"] for r in rows(WORK / "pairs.jsonl")}
    reserve = {r["group_id"] for r in rows(WORK / "reserved.jsonl")}
    assert groups.isdisjoint(reserve)
    eligible = [r for r in rows(WORK / "verified.jsonl") if r["group_id"] in groups]
    pending = [r for r in eligible if r["key"] not in seen or r["rank"] > 1]
    rng = random.Random(SEED)
    rng.shuffle(pending)
    packets = [(WORK / "spot", rows(WORK / "spot-review.jsonl"), rows(WORK / "spot-map.jsonl"))]
    for i in range(0, len(pending), 61):
        packet, keys = [], []
        for n, r in enumerate(pending[i : i + 61], 1):
            flip = rng.randrange(2)
            choices = [r["chosen"], r["rejected"]]
            if flip:
                choices.reverse()
            packet.append(
                {
                    "id": str(n),
                    "left": r["left"],
                    "before": r["before"],
                    "right": r["right"],
                    "options": choices,
                }
            )
            keys.append({"id": str(n), "key": r["key"], "chosen_index": flip, "rank": r["rank"]})
        prefix = STRICT / f"part{i // 61}"
        save(prefix.with_name(prefix.name + "-review.jsonl"), packet)
        save(prefix.with_name(prefix.name + "-map.jsonl"), keys)
        packets.append((prefix, packet, keys))
    if not fit:
        return
    candidates = {(r["key"], r["rank"]): r for r in eligible}
    counts = Counter()
    approved = []
    signatures = {}
    for prefix, packet, keys in packets:
        path = prefix.with_name(prefix.name + "-verdicts.json")
        votes = json.loads(path.read_text(encoding="utf-8-sig"))
        signatures[prefix.name] = sha(path)
        assert set(votes) == {x["id"] for x in keys}
        for item, record in zip(packet, keys, strict=True):
            assert item["id"] == record["id"]
            r = candidates.pop((record["key"], record.get("rank", 1)))
            flip = record["chosen_index"]
            assert all(item[k] == r[k] for k in ("left", "before", "right"))
            assert (
                item["options"][flip] == r["chosen"] and item["options"][1 - flip] == r["rejected"]
            )
            labels, reason = votes[record["id"]]
            assert len(labels) == 2 and set(labels) <= set("PMQB") and (labels == "PP" or reason)
            counts[labels[flip] + labels[1 - flip]] += 1
            if labels == "PP":
                approved.append({k: v for k, v in r.items() if k != "role"})
    assert not candidates
    # One per group where possible. Additional pairs are disjoint at the candidate level.
    rng.shuffle(approved)
    approved.sort(key=lambda x: x["rank"])
    first, others = {}, []
    for r in approved:
        if r["key"] in first:
            others.append(r)
        else:
            first[r["key"]] = r
    chosen = list(first.values()) + others[: max(0, 220 - len(first))]
    rng.shuffle(chosen)
    assert len({r[k + "_hash"] for r in chosen for k in ("chosen", "rejected")}) == len(chosen) * 2
    save(STRICT / "pairs.jsonl", chosen)
    save(STRICT / "approved.jsonl", approved)
    fields = [
        "id",
        "source",
        "generator",
        "before",
        "chosen",
        "rejected",
        "gain_pp",
        "separation_pp",
        "original_score",
        "chosen_score",
        "rejected_score",
        "rank",
    ]
    with (STRICT / "training.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(chosen)
    save(STRICT / "reserved.jsonl", rows(WORK / "reserved.jsonl"))
    data = {
        "reviews": signatures,
        "eligible": len(eligible),
        "labels": counts,
        "approved": len(approved),
        "distinct": len(first),
        "fitted": len(chosen),
        "pairs_sha256": sha(STRICT / "pairs.jsonl"),
    }
    (DEST / "selection.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data)


if __name__ == "__main__":
    review(sys.argv[1] == "finalize")
