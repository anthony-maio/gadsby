"""Score the two locked policies against the previous fixed-count runs."""

import csv
import json
from collections import Counter
from statistics import median

from adaptive_gate import FLOORS
from adaptive_pool import FIXED, OUT, PREVIOUS, WORK
from adaptive_review import records
from choice_select import digest, rows, save
from multi_report import compare, describe, usable
from sentence_r2_view import review

ARMS = (*FIXED, *FLOORS)


def grade():
    data = rows(WORK / "locked.jsonl")
    assert data == list(records())
    prior = {r[k]["hash"]: r[k] for r in data for k in FIXED[1:]}
    packet = {q["blind"]: q for q in rows(WORK / "blind.jsonl")}
    judges = [
        json.loads((WORK / f"judge{i}.json").read_text(encoding="utf-8-sig")) for i in (1, 2, 3)
    ]
    for verdict in judges:
        assert verdict.keys() == packet.keys()
        assert all(len(v) == 3 and v[2].strip() for v in verdict.values())
    used = set()
    for r in data:
        for name in FLOORS:
            v = r[name]
            if not v["count"]:
                assert v["hash"] == r["original"]["hash"]
                v.update(
                    meaning="none",
                    preference="none",
                    reasons=[],
                    votes=[],
                    rating_source="unchanged",
                )
            else:
                b = v["blind"]
                if v["hash"] in prior:
                    previous = prior[v["hash"]]
                    assert previous["text"] == v["text"] and previous["blind"] == b
                    checked = review(previous["votes"])
                    source = "previous"
                else:
                    assert (
                        packet[b]["before"] == r["original"]["text"]
                        and packet[b]["after"] == v["text"]
                    )
                    used.add(b)
                    checked = review([j[b] for j in judges])
                    source = "fresh"
                v.update(**checked, reasons=[t[2] for t in checked["votes"]], rating_source=source)
            v["qualified"] = usable(v) and v["drop_pp"] >= 1
    assert used == {x["blind"] for x in rows(WORK / "review.jsonl")}
    diagnostics = rows(WORK / "diagnostic.jsonl")
    docs = {digest(x["text"]): x["text"] for x in rows(WORK / "docs.jsonl")}
    by_id = {r["id"]: r for r in data}
    for x in diagnostics:
        b = x["blind"]
        h = x["hash"]
        original = by_id[x["id"]]["original"]["text"]
        if h in prior:
            checked = review(prior[h]["votes"])
        else:
            assert packet[b]["before"] == original and packet[b]["after"] == docs[h]
            used.add(b)
            checked = review([j[b] for j in judges])
        x.update(
            **checked,
            before=original,
            after=docs[h],
            selected_by=[k for k in FLOORS if by_id[x["id"]][k]["hash"] == h],
        )
    assert used == set(packet)
    save(OUT / "changed-verdicts.jsonl", diagnostics)
    return data


def report():
    data = grade()
    out = {name: describe(data, name) for name in ARMS}
    prev = json.loads((PREVIOUS / "summary.json").read_text())["all"]
    for name in FIXED:
        assert json.loads(json.dumps(out[name])) == prev[name]
    for name in FLOORS:
        group = out[name]
        ps = [r[name] for r in data]
        steps = [s for v in ps for s in v["steps"] if s["accepted"]]
        drops = [s["before_pct"] - s["after_pct"] for s in steps]
        group.update(
            edits_by_passage=Counter(v["count"] for v in ps),
            step_counts=[sum(v["steps"][i]["accepted"] for v in ps) for i in range(3)],
            skipped=Counter(s["reason"] for v in ps for s in v["steps"] if not s["accepted"]),
            rated_by=Counter(v["rating_source"] for v in ps),
            accepted_steps=len(steps),
            median_step_drop_pp=median(drops) if drops else None,
            steps_under_pp={str(t): sum(x < t for x in drops) for t in (0.001, 0.01, 0.10, 1)},
            loss_ids=[r["id"] for r in data if r[name]["count"] and not usable(r[name])],
            acceptable_by_count={
                str(n): sum(usable(v) and v["count"] == n for v in ps) for n in range(1, 4)
            },
        )
    out["paired"] = {
        k + "_to_" + name: compare(data, k, name) for k in FIXED[1:] for name in FLOORS
    }
    out["paired"]["adaptive_to_tenth"] = compare(data, "adaptive", "tenth")
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    save(OUT / "cases.jsonl", data)
    with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "source",
                "arm",
                "edits",
                "changed_slots",
                "meaning",
                "prose",
                "acceptable",
                "qualified",
                "document_score_pct",
                "drop_pp",
                "label",
                "mark_1_pct",
                "mark_2_pct",
                "mark_3_pct",
                "text",
            ]
        )
        for row in data:
            for name in ARMS:
                v = row[name]
                writer.writerow(
                    [
                        row["id"],
                        row["source"],
                        name,
                        v["count"],
                        " ".join(map(str, v["changed_slots"])),
                        v.get("meaning"),
                        v.get("preference"),
                        usable(v) if v["count"] else None,
                        v.get("qualified"),
                        v["document_pct"],
                        v.get("drop_pp"),
                        v["label"],
                        *v["scores"],
                        v["text"],
                    ]
                )
    with (OUT / "decisions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = [
            "slot",
            "eligible",
            "lower",
            "passed",
            "accepted",
            "reason",
            "before_pct",
            "after_pct",
            "vote_id",
        ]
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "policy", *fields])
        for row in data:
            for name in FLOORS:
                for step in row[name]["steps"]:
                    writer.writerow([row["id"], name, *[step[f] for f in fields]])
    for k in ARMS[1:]:
        t = out[k]
        print(
            k, t["edited"], t["acceptable"], t["qualified"], t["good_relabels"], t["document_pct"]
        )


if __name__ == "__main__":
    report()
