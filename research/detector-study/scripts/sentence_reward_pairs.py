"""Construct offline Smaug preferences from independently reviewed sentence rewrites."""

import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from statistics import mean, median

from open_detector_probe import digest, read
from sentence_forced import check, dump, words
from sentence_reward_sample import COUNT, DRAWS, OUT, SEED, WORK, inputs
from smaug_setup import REV

MARGIN = 0.10


def numbers(t):
    return sorted(re.findall(r"\d+(?:[.,]\d+)*%?", t))


def prepare(part=None):
    train = list(read(WORK / "train-cases.jsonl"))
    assert inputs() == train
    if part is None:
        part = WORK
        files = sorted(WORK.glob("batch-*.jsonl"))
    else:
        number = int(part)
        assert 0 <= number < 4
        part = WORK / f"part{number}"
        part.mkdir(exist_ok=True)
        train.sort(key=lambda c: len(c["before"].split()))
        train = train[40 * number : 40 * (number + 1)]
        dump(part / "train-cases.jsonl", train)
        files = [WORK / f"batch-{n:02d}.jsonl" for n in range(10 * number, 10 * (number + 1))]
    by_key = {r["key"]: r for r in train}
    draws = [row for file in files for row in read(file)]
    assert len(draws) == len(train) * DRAWS and {(r["key"], r["draw"]) for r in draws} == {
        (k, n) for k in by_key for n in range(DRAWS)
    }
    docs = []
    for c in train:
        a = len(c["left"])
        docs.append(
            {"text": c["left"] + c["before"] + c["right"], "interval": [a, a + len(c["before"])]}
        )
    seen = set()
    for row in draws:
        c = by_key[row["key"]]
        status = check(row, c)
        assert status == row["status"]
        text = row["raw"].strip()
        h = digest(c["left"] + text + c["right"])
        full = c["left"] + text + c["right"]
        ident = (row["key"], tuple(words(text)))
        if status == "edit":
            if numbers(text) != numbers(c["before"]):
                status = "numbers"
            elif len(full.split()) < 55 or len(words(text)) < len(words(c["before"])) * 0.5:
                status = "short"
            elif ident in seen:
                status = "duplicate"
            else:
                seen.add(ident)
                a = len(c["left"])
                docs.append({"text": full, "interval": [a, a + len(text)]})
        row.update(sha256=h, screen=status)
    assert len({digest(d["text"]) for d in docs}) == len(docs)
    random.Random(SEED).shuffle(docs)
    print("Screens", Counter(r["screen"] for r in draws))
    print("Draws", dump(part / "draws.jsonl", draws))
    print("Score", len(docs), dump(part / "docs.jsonl", docs))


def ordered_groups(part=WORK):
    docs = list(read(part / "docs.jsonl"))
    scores = list(read((OUT if part == WORK else part) / "train-smaug.jsonl"))
    assert len(scores) == len(docs)
    by_hash = {}
    for doc, r in zip(docs, scores, strict=True):
        assert digest(doc["text"]) == r["sha256"] and not r["truncated"] and not r["short"]
        assert r["revision"] == REV
        by_hash[r["sha256"]] = r
    outputs = defaultdict(list)
    for row in read(part / "draws.jsonl"):
        if row["screen"] != "edit":
            continue
        k, h = row["key"], row["sha256"]
        d = 100 * (by_hash[k]["marked_score"] - by_hash[h]["marked_score"])
        outputs[k].append(
            {
                "id": h[:12],
                "sha256": h,
                "text": row["raw"].strip(),
                "draw": row["draw"],
                "gain_pp": d,
                "original": by_hash[k]["marked_score"],
                "score": by_hash[h]["marked_score"],
            }
        )
    for c in read(part / "train-cases.jsonl"):
        vs = sorted(outputs[c["key"]], key=lambda x: (-x["gain_pp"], x["sha256"]))
        yield c, vs, by_hash[c["key"]]["verdict"]


def qualifies(vs, margin=MARGIN):
    return (
        len(vs) >= 2
        and vs[0]["gain_pp"] >= margin
        and vs[0]["gain_pp"] - vs[-1]["gain_pp"] >= margin
    )


def packet(number=None):
    part = WORK if number is None else WORK / f"part{int(number)}"
    groups = list(ordered_groups(part))
    assert sum(len(v) for _, v, _ in groups) == len({i["id"] for _, v, _ in groups for i in v})
    rng = random.Random(SEED + 1)
    rows = []
    for c, vs, _ in groups:
        if not qualifies(vs):
            continue
        variants = [{"id": v["id"], "text": v["text"]} for v in vs]
        rng.shuffle(variants)
        rows.append(
            {
                "id": c["id"],
                "left": c["left"],
                "before": c["before"],
                "right": c["right"],
                "options": variants,
            }
        )
    rng.shuffle(rows)
    print("Original verdicts", Counter(t for _, _, t in groups))
    print("Counts", Counter(len(v) for _, v, _ in groups))
    print(
        "Review", len(rows), sum(len(r["options"]) for r in rows), dump(part / "packet.jsonl", rows)
    )


def combine():
    prepare()
    parts = [WORK / f"part{n}" for n in range(4)]
    scores = {r["sha256"]: r for part in parts for r in read(part / "train-smaug.jsonl")}
    docs = list(read(WORK / "docs.jsonl"))
    assert len(scores) == len(docs)
    dump(OUT / "train-smaug.jsonl", [scores[digest(r["text"])] for r in docs])
    dump(WORK / "packet.jsonl", [r for part in parts for r in read(part / "packet.jsonl")])
    for i in (1, 2):
        votes = {}
        for part in parts:
            data = json.loads((part / f"gate{i}.json").read_text(encoding="utf-8-sig"))
            assert set(data) == {r["id"] for r in read(part / "packet.jsonl")}
            votes.update(data)
        (WORK / f"gate{i}.json").write_text(json.dumps(votes, indent=2) + "\n")
    preferences()


def preferences():
    all_groups = list(ordered_groups())
    review = list(read(WORK / "packet.jsonl"))
    assert {r["id"] for r in review} == {c["id"] for c, vs, _ in all_groups if qualifies(vs)}
    votes = [json.loads((WORK / f"gate{i}.json").read_text(encoding="utf-8-sig")) for i in (1, 2)]
    codes = {"P", "M", "Q", "B"}
    for vote in votes:
        assert set(vote) == {r["id"] for r in review}
        assert all(
            len(vote[r["id"]]) == len(r["options"]) and set(vote[r["id"]]) <= codes for r in review
        )
    accepted = {}
    for r in review:
        for j, v in enumerate(r["options"]):
            accepted[v["id"]] = "".join(vote[r["id"]][j] for vote in votes)
    print("Votes", Counter(accepted.values()))
    rows = []
    audit = []
    counts = {}
    for margin in (MARGIN, 0.25, 0.50):
        info = Counter()
        for c, vs, _ in all_groups:
            if not qualifies(vs, margin):
                continue
            info["eligible_before_review"] += 1
            pool = [v for v in vs if accepted[v["id"]] == "PP"]
            if len(pool) >= 2:
                info["two_approved"] += 1
            if margin == MARGIN:
                audit.extend(
                    {"key": c["key"], "source_id": c["id"], **v, "judgments": accepted[v["id"]]}
                    for v in vs
                )
            if not qualifies(pool, margin):
                continue
            info["training_pairs"] += 1
            if margin == MARGIN:
                high, low = pool[0], pool[-1]
                rows.append(
                    {
                        **c,
                        "chosen": high["text"],
                        "rejected": low["text"],
                        "chosen_hash": high["sha256"],
                        "rejected_hash": low["sha256"],
                        "gain_pp": high["gain_pp"],
                        "separation_pp": high["gain_pp"] - low["gain_pp"],
                    }
                )
        counts[str(margin)] = dict(info)
    print(counts)
    assert len(rows) == len({r["key"] for r in rows})
    dump(OUT / "reviewed.jsonl", audit)
    h = dump(WORK / "pairs.jsonl", rows)
    lowest = [vs[0] for _, vs, _ in all_groups if qualifies(vs)]
    gains = [r["gain_pp"] for r in rows]
    meta = {
        "counts": counts,
        "pair_count": len(rows),
        "pairs_sha256": h,
        "input_count": COUNT,
        "draws": DRAWS,
        "judgments": dict(Counter(accepted.values())),
        "lowest_score_votes": dict(Counter(accepted[v["id"]] for v in lowest)),
        "lowest_score_both_meaning_concerns": sum(
            set(accepted[v["id"]]) <= set("MB") for v in lowest
        ),
        "chosen_gain_mean_pp": mean(gains) if gains else None,
        "chosen_gain_median_pp": median(gains) if gains else None,
        "train_sources": dict(Counter(r["source"] for r in rows)),
        "score_hash": hashlib.sha256((OUT / "train-smaug.jsonl").read_bytes()).hexdigest(),
    }
    (OUT / "selection.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(len(rows), h)


if __name__ == "__main__":
    {"prepare": prepare, "packet": packet, "preferences": preferences, "combine": combine}[
        sys.argv[1]
    ](*sys.argv[2:])
