"""Rebuild the training selection from the two reviews and official passage scores."""

import csv
import json
import random
import sys
import zipfile
from collections import Counter
from statistics import mean, median

from open_detector_probe import digest
from scale_bundle import OUT, WORK
from scale_screen import SEED, WEIGHT_HASH, passage, rows, save, sha
from scale_select import MARGIN, SIZE, finalize, pairs, shard, validated
from sentence_forced import words
from smaug_setup import REV


def mining(starts, verify=True):
    status, votes = Counter(), Counter()
    evidence, options = {}, {}
    log = (WORK / "mine.log").read_text(encoding="utf8") if verify else ""
    for start in starts:
        path = WORK / f"scored-{start:05d}.zip"
        with zipfile.ZipFile(path) as z:
            raw = [json.loads(t) for t in z.read(path.stem + ".jsonl").splitlines()]
        assert len(raw) == SIZE * 16
        status.update(r["status"] for r in raw)
        if verify:
            signature = f"scored {start} {sum(r['status'] == 'edit' for r in raw)} {sha(path)}"
            assert signature in log, signature
        evidence[str(start)] = {
            f.name: sha(f)
            for f in [
                path,
                *(
                    shard(start) / f
                    for f in ["review.jsonl", "gate1.json", "gate2.json", "options.jsonl"]
                ),
            ]
        }
        for r in validated(start):
            assert r["key"] not in options
            options[r["key"]] = r["options"]
            votes.update(v["judgments"] for v in r["options"])
    prelim = {k: pairs(v) for k, v in options.items() if pairs(v)}
    first = sum(bool(pairs([v for v in options[k] if v["draw"] < 8])) for k in prelim)
    stats = {
        "passages": len(starts) * SIZE,
        "draws": sum(status.values()),
        "status": dict(status),
        "reviewed_prompts": len(options),
        "reviewed_edits": sum(votes.values()),
        "reviews": dict(votes),
        "approved_edits": votes["PP"],
        "provisional_pairs": sum(map(len, prelim.values())),
        "provisional_prompts": len(prelim),
        "provisional_first_eight_among_shortlist": first,
    }
    return stats, options, evidence


def audit(tags):
    starts = sorted(int(p.name.split("-")[1]) for p in WORK.glob("shard-*"))
    stats, options, evidence = mining(starts)
    data = rows(WORK / "selected.jsonl")
    gold, inputs = {}, set()
    for tag in tags:
        refs = rows(WORK / f"{tag}-refs.jsonl")
        docs = []
        for rec in refs:
            c = data[rec["index"]]
            k = c["key"]
            assert k not in inputs and pairs(options[k])
            inputs.add(k)
            assert rec["choices"] == [v for v in options[k] if v["judgments"] == "PP"]
            docs.append(passage(c))
            docs.extend(passage(c, v["raw"]) for v in rec["choices"])
        scores = WORK / f"{tag}-scores.jsonl"
        assert docs == rows(WORK / f"{tag}-in.jsonl")
        assert f"DONE {len(docs)} {sha(scores)}" in (WORK / f"{tag}.log").read_text(encoding="utf8")
        for doc, s in zip(docs, rows(scores), strict=True):
            k = digest(doc["text"])
            assert s["sha256"] == k and k not in gold
            gold[k] = s
        evidence[tag] = {
            f"{tag}-{n}.jsonl": sha(WORK / f"{tag}-{n}.jsonl") for n in ("refs", "scores", "in")
        }
    assert inputs == {k for k, v in options.items() if pairs(v)}
    groups = finalize(tags, 0)
    verified = [r for g in groups for r in g]
    trained = rows(WORK / "pairs.jsonl")
    known = {(r["chosen_hash"], r["rejected_hash"]): r for r in verified}
    assert all(r == known[r["chosen_hash"], r["rejected_hash"]] for r in trained)
    assert len(trained) == min(320, len(verified))
    assert len({r["group_id"] for r in trained}) == min(len(groups[0]), len(trained))
    assert len({r[t + "_hash"] for r in trained for t in ("chosen", "rejected")}) == 2 * len(
        trained
    )
    used = {r["chosen_hash"] for r in trained}
    trained_groups = {r["group_id"] for r in trained}
    archive = []
    for r in verified:
        if r["chosen_hash"] in used:
            role = "train"
        elif r["group_id"] not in trained_groups and r["rank"] == 1:
            role = "reserved"
        else:
            role = "unused_secondary"
        archive.append({**r, "role": role})
    save(WORK / "verified.jsonl", archive)
    calibrated = {}
    for k in inputs:
        for v in options[k]:
            if v["judgments"] == "PP":
                v["gain"] = 100 * (gold[k]["marked_score"] - gold[v["sha256"]]["marked_score"])
                calibrated[v["sha256"]] = v
    first8 = {r["key"] for r in groups[0] if pairs([v for v in options[r["key"]] if v["draw"] < 8])}
    table = []
    for r in trained:
        assert r["split"] == "train" and min(r["gain_pp"], r["separation_pp"]) >= MARGIN
        item = {
            f: r[f]
            for f in (
                "id",
                "source",
                "generator",
                "rank",
                "before",
                "chosen",
                "rejected",
                "gain_pp",
                "separation_pp",
            )
        }
        for side in ("chosen", "rejected"):
            variant = calibrated[r[side + "_hash"]]
            assert variant["raw"] == r[side] and variant["judgments"] == "PP"
            item[side + "_draw"] = variant["draw"] + 1
            item[side + "_words"] = len(words(r[side]))
        item["first_eight_had_pair"] = r["key"] in first8
        table.append(item)

    with (WORK / "training.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    stats.update(
        selection_seed=SEED + 30,
        smaug_revision=REV,
        parent_sha256=WEIGHT_HASH,
        pool=len(rows(WORK / "pool.jsonl")),
        selected=len(data),
        individual_scores=len(gold),
        verified_prompts=len(groups[0]),
        verified_pairs=len(verified),
        verified_first_eight_among_shortlist=len(first8),
        verified_needing_late_among_shortlist=len(groups[0]) - len(first8),
        pairs=len(trained),
        train_prompts=len({r["key"] for r in trained}),
        sources=dict(Counter(r["source"] for r in trained)),
        chosen_from_late_draws=sum(r["chosen_draw"] > 8 for r in table),
        using_late_draws=sum(max(r["chosen_draw"], r["rejected_draw"]) > 8 for r in table),
        first_eight_had_pair=sum(r["first_eight_had_pair"] for r in table),
        mean_chosen_words=mean(r["chosen_words"] for r in table),
        mean_rejected_words=mean(r["rejected_words"] for r in table),
        median_gain_pp=median(r["gain_pp"] for r in trained),
        median_separation_pp=median(r["separation_pp"] for r in trained),
        mean_gain_pp=mean(r["gain_pp"] for r in trained),
        minimum_gain_pp=min(r["gain_pp"] for r in trained),
        minimum_separation_pp=min(r["separation_pp"] for r in trained),
        pairs_sha256=sha(WORK / "pairs.jsonl"),
    )
    print(json.dumps({k: v for k, v in stats.items() if k != "reviews"}, indent=2))
    evidence["run"] = {
        n: sha(WORK / n)
        for n in (
            "pool.jsonl",
            "baseline.jsonl",
            "selected.jsonl",
            "mine.log",
            "training.csv",
            "verified.jsonl",
            "pairs.jsonl",
        )
    }
    for name, payload in [("selection", stats), ("hashes", evidence)]:
        (OUT / (name + ".json")).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def spot_check():
    """A third, independent read of a fixed training sample. Never used for selection."""
    rng = random.Random(121750)
    packet, keys = [], []
    for n, r in enumerate(rng.sample(rows(WORK / "pairs.jsonl"), 50), 1):
        flip = rng.randrange(2)
        options = [r["chosen"], r["rejected"]]
        if flip:
            options.reverse()
        packet.append(
            {
                "id": str(n),
                "left": r["left"],
                "before": r["before"],
                "right": r["right"],
                "options": options,
            }
        )
        keys.append({"id": str(n), "key": r["key"], "chosen_index": flip})
    save(WORK / "spot-review.jsonl", packet)
    save(WORK / "spot-map.jsonl", keys)
    path = WORK / "spot-verdicts.json"
    if not path.exists():
        return
    judgments = json.loads(path.read_text(encoding="utf-8-sig"))
    assert set(judgments) == {r["id"] for r in keys}
    by_side = {"chosen": Counter(), "rejected": Counter()}
    for item in keys:
        labels, reason = judgments[item["id"]]
        assert len(labels) == 2 and set(labels) <= set("PQMB")
        assert labels == "PP" or reason
        by_side["chosen"][labels[item["chosen_index"]]] += 1
        by_side["rejected"][labels[1 - item["chosen_index"]]] += 1
    summary = {
        "pairs": len(keys),
        "accepted_both": sum(x[0] == "PP" for x in judgments.values()),
        "sides": by_side,
        "reviews_sha256": sha(path),
    }
    print(summary)
    (OUT / "spot-check.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["spot"]:
        spot_check()
    else:
        audit(sys.argv[1:])
