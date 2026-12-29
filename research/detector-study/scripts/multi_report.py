"""Report fixed-site and whole-passage outcomes with paired comparisons."""

import csv
import json
import random
import sys
from collections import Counter
from statistics import mean, median

from choice_select import digest, rows, save
from multi_bundle import OUT, PREVIOUS, WORK
from multi_select import NAMES, SEED, check_scores
from sentence_r2_view import review

ARMS = (*NAMES, "prior")


def verify():
    by = check_scores("final")
    assert len(by) == 220
    locked = rows(WORK / "selected.jsonl")
    old = rows(PREVIOUS / "cases.jsonl")
    docs = rows(WORK / "final.jsonl")
    data = []
    assert len(locked) == len(old) == 55
    assert len({x["id"] for x in old}) == 55
    for i, (f, c) in enumerate(zip(locked, old, strict=True)):
        assert f["id"] == c["id"]
        r = {k: f[k] for k in ("id", "source")}
        t0 = c["left"] + c["before"] + c["right"]
        texts = []
        for n, name in enumerate(NAMES):
            arm = f["arms"][name]
            doc = docs[4 * i + n]
            h = digest(doc["text"])
            assert arm["hash"] == h and arm["count"] == n
            raw = by[h]
            v = {
                **doc,
                **arm,
                "label": raw["verdict"],
                "scores": [100 * q for q in raw["scores"]],
                "flagged": raw["flagged"],
                "document_pct": 100 * raw["document_score"],
            }
            if not n:
                assert doc["text"] == t0
                assert [len(c["left"]), len(c["left"]) + len(c["before"])] == doc["intervals"][0]
            spans = doc["intervals"]
            assert len(spans) == len(v["scores"]) == len(v["flagged"]) == 3
            words = [doc["text"][a:b] for a, b in spans]
            texts.append(words)
            for mark, text in enumerate(words):
                assert text == (f["chosen"][mark]["after"] if mark < n else texts[0][mark])
                assert (text != texts[0][mark]) == (mark < n)
            unmarked = doc["text"]
            for j, (a, b) in sorted(enumerate(spans), key=lambda p: -p[1][0]):
                unmarked = unmarked[:a] + texts[0][j] + unmarked[b:]
            assert unmarked == t0
            r[name] = v
        p = c["prose8"]
        assert bool(p) == r["one"]["screened"]
        if p:
            assert r["one"]["hash"] == p["hash"]
            r["prior"] = {**r["one"], **{k: p[k] for k in ("meaning", "preference", "reasons")}}
        else:
            r["prior"] = {
                **r["original"],
                "screened": False,
                "meaning": "none",
                "preference": "none",
                "reasons": [],
            }
        data.append(r)
    assert sum(r["prior"]["count"] for r in data) == 43
    assert all(r["original"]["label"] == "AI" for r in data)
    print("Document counts", {k: Counter(r[k]["label"] for r in data) for k in ARMS})
    print("Document means", {k: round(mean(r[k]["document_pct"] for r in data), 4) for k in ARMS})
    return data


def usable(v):
    return v["meaning"] == "pass" and v["preference"] != "worse"


def votes(data):
    packet = rows(WORK / "review.jsonl")
    b = {p["blind"]: p for p in packet}
    assert len(b) == len(packet) == 165
    judges = [
        json.loads((WORK / f"judge{i}.json").read_text(encoding="utf-8-sig")) for i in (1, 2, 3)
    ]
    for j in judges:
        assert j.keys() == b.keys() and all(len(z) == 3 and z[2].strip() for z in j.values())
    for r in data:
        source = r["original"]
        for key in ARMS[1:]:
            v = r[key]
            if key != "prior":
                h = v["blind"]
                assert h == digest("multi-review:" + v["hash"])[:12]
                assert b[h]["before"] == source["text"] and b[h]["after"] == v["text"]
                summary = review([j[h] for j in judges])
                v.update(summary, reasons=[vote[2] for vote in summary["votes"]])
            v["drop_pp"] = source["document_pct"] - v["document_pct"]
            v["qualified"] = usable(v) and v["drop_pp"] >= 1
            v["changed"] = v["label"] != source["label"]


def describe(data, key):
    vals = [x[key] for x in data]
    result = {
        "n": len(vals),
        "edited": sum(v["count"] > 0 for v in vals),
        "screened": sum(v["screened"] and bool(v["count"]) for v in vals),
        "verdicts": Counter(v["label"] for v in vals),
        "document_pct": mean(v["document_pct"] for v in vals),
        "mark_pct": [mean(v["scores"][i] for v in vals) for i in range(3)],
        "three_mark_average": mean(mean(v["scores"]) for v in vals),
        "mark_unflagged": [sum(not v["flagged"][i] for v in vals) for i in range(3)],
    }
    if key != "original":
        result.update(
            meaning=Counter(v["meaning"] for v in vals),
            prose=Counter(v["preference"] for v in vals),
            acceptable=sum(usable(v) for v in vals),
            better_and_faithful=sum(usable(v) and v["preference"] == "better" for v in vals),
            qualified=sum(v["qualified"] for v in vals),
            better_and_qualified=sum(v["qualified"] and v["preference"] == "better" for v in vals),
            qualified_ids=[r["id"] for r in data if r[key]["qualified"]],
            relabels=[r["id"] for r in data if r[key]["changed"]],
            good_relabels=[r["id"] for r in data if r[key]["changed"] and usable(r[key])],
            qualified_at_pp={
                str(t): sum(usable(v) and v["drop_pp"] >= t for v in vals)
                for t in (0.10, 0.5, 1, 5)
            },
            mean_drop_pp=mean(v["drop_pp"] for v in vals),
            median_drop_pp=median(v["drop_pp"] for v in vals),
            accepted_only_mean=mean(
                r[key]["document_pct"] if usable(r[key]) else r["original"]["document_pct"]
                for r in data
            ),
        )
    return result


def compare(data, a, b):
    delta = [r[b]["document_pct"] - r[a]["document_pct"] for r in data]
    rand = random.Random(SEED)
    means = sorted(sum(rand.choices(delta, k=len(data))) / len(data) for _ in range(10000))

    def transition(test):
        return {
            "gains": [r["id"] for r in data if test(r[b]) and not test(r[a])],
            "losses": [r["id"] for r in data if test(r[a]) and not test(r[b])],
        }

    return {
        "mean_delta_pp": mean(delta),
        "median_delta_pp": median(delta),
        "bootstrap_95": [means[249], means[9749]],
        "lower_by_1": sum(d <= -1 for d in delta),
        "higher_by_1": sum(d >= 1 for d in delta),
        "acceptable": transition(usable),
        "qualified": transition(lambda v: v["qualified"]),
        "meaning_transitions": Counter(r[a]["meaning"] + " to " + r[b]["meaning"] for r in data),
    }


def report():
    data = verify()
    votes(data)
    save(OUT / "cases.jsonl", data)
    summary = {}
    for subset, group in {
        "all": data,
        "screened": [r for r in data if r["three"]["screened"]],
        "screened_two": [r for r in data if r["two"]["screened"]],
        "screened_one": [r for r in data if r["one"]["screened"]],
    }.items():
        if not group:
            continue
        trial = {key: describe(group, key) for key in ARMS}
        trial["comparisons"] = {
            a + "_to_" + b: compare(group, a, b)
            for a, b in (
                ("one", "two"),
                ("one", "three"),
                ("two", "three"),
                ("prior", "two"),
                ("prior", "three"),
            )
        }
        summary[subset] = trial
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "source",
                "arm",
                "edits",
                "screened",
                "document_pct",
                "drop_pp",
                "label",
                "first_pct",
                "second_pct",
                "third_pct",
                "meaning",
                "prose",
                "acceptable",
                "qualified",
                "text",
            ]
        )
        for r in data:
            for name in ARMS:
                v = r[name]
                writer.writerow(
                    [
                        r["id"],
                        r["source"],
                        name,
                        v["count"],
                        v["screened"] if v["count"] else "",
                        v["document_pct"],
                        v.get("drop_pp"),
                        v["label"],
                        *v["scores"],
                        v.get("meaning"),
                        v.get("preference"),
                        usable(v) if v["count"] else "",
                        v.get("qualified"),
                        v["text"],
                    ]
                )
    print(
        {
            k: [a[k]["n"], a[k]["acceptable"], a[k]["qualified"]]
            for a in [summary["all"]]
            for k in ARMS[1:]
        }
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        verify()
    else:
        report()
