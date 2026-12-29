"""Prepare isolated training and evaluation sets. Keep the answer key local."""

import json
import random
from collections import Counter

from open_detector_probe import digest, read
from sentence_candidates import SENT, WORK, write
from smaug_inputs import frozen


def packet(left, before, right):
    return left + "<edit>" + before + "</edit>" + right


def build():
    pool = list(read(WORK / "candidates.jsonl"))
    assert len(pool) == 375
    decisions = {}
    for j, k in enumerate("abc"):
        review = json.loads((WORK / f"review-{k}.json").read_text(encoding="utf-8-sig"))
        assert set(map(int, review)) == set(range(j * 125, (j + 1) * 125))
        decisions.update(review)
    adjust = WORK / "adjust.json"
    if adjust.exists():
        decisions.update(json.loads(adjust.read_text(encoding="utf-8-sig")))
    groups = set()
    edits, keeps = [], []
    origins = Counter()
    for i, raw in enumerate(pool):
        choice = decisions[str(i)]
        if choice == "skip":
            continue
        groups.add(raw["group"])
        target = {"accept": raw["after"], "keep": "KEEP"}.get(choice, choice)
        if target == raw["before"]:
            target = "KEEP"
        assert isinstance(target, str) and target.strip() == target and len(target) >= 4
        if target != "KEEP":
            assert "\n" not in target and "<edit>" not in target and len(target.split()) < 64
        origins[choice if choice in ("keep", "accept") else "custom"] += 1
        pair = {
            "id": i,
            "marked": packet(raw["left"], raw["before"], raw["right"]),
            "target": target,
        }
        (keeps if target == "KEEP" else edits).append(pair)
    rng = random.Random(701)
    rng.shuffle(keeps)
    train = edits + keeps[: len(edits) // 3]
    rng.shuffle(train)
    cases = frozen()
    assert not {r["group"] for r in cases} & groups
    index = {}
    for r in cases:
        if r["cohort"] == "insert":
            spans = [list(m.span()) for m in SENT.finditer(r["text"])]
            index[r["id"]] = spans.index(r["interval"])
    tests = []
    for r in cases:
        if r["cohort"] == "pure":
            continue
        t = r["text"]
        a, b = list(SENT.finditer(t))[index[r["id"]]].span()
        if r["cohort"] == "insert":
            assert [a, b] == r["interval"]
        key = digest(t)
        assert all(t[a:b] not in item["marked"] and t[a:b] != item["target"] for item in train)
        tests.append(
            {
                "key": key,
                "id": r["id"],
                "cohort": r["cohort"],
                "left": t[:a],
                "before": t[a:b],
                "right": t[b:],
                "index": index[r["id"]],
            }
        )
    assert len(tests) == 64
    masked = [
        {"key": t["key"], "marked": packet(t["left"], t["before"], t["right"])} for t in tests
    ]
    assert len({r["marked"] for r in train + masked}) == len(train) + len(masked)
    write("train.jsonl", train)
    write("eval.jsonl", masked)
    write("key.jsonl", tests)
    write(
        "admissions.jsonl",
        [
            {"id": r["id"], "group": pool[r["id"]]["group"], "choice": decisions[str(r["id"])]}
            for r in train
        ],
    )
    print(
        "Reviewed",
        origins,
        "train",
        len(train),
        "changed",
        len(edits),
        "groups",
        len({pool[r["id"]]["group"] for r in train}),
        "evaluation",
        len(tests),
    )


if __name__ == "__main__":
    build()
