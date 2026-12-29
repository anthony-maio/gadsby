"""Validate the nested comparisons and record review drift, screen counts and hashes."""

import csv
import json
from collections import Counter

from choice_select import digest, rows, sha
from multi_bundle import OUT, PREVIOUS, PRIOR, WORK
from multi_prepare import extras
from multi_report import ARMS, usable
from multi_select import grades


def main():
    data = rows(OUT / "cases.jsonl")
    docs = rows(WORK / "final.jsonl")
    scores = rows(OUT / "final-scores.jsonl")
    assert len(data) == 55 and len(docs) == len(scores) == 220
    lines = list(csv.DictReader((OUT / "comparison.csv").open(encoding="utf-8-sig")))
    assert len(lines) == 275
    summary = json.loads((OUT / "summary.json").read_text())
    changes = Counter()
    for i, r in enumerate(data):
        before = r["original"]
        first = r["one"]
        old = r["prior"]
        if old["count"]:
            assert old["text"] == first["text"]
            changes["repeated"] += 1
            changes["meaning_agrees"] += old["meaning"] == first["meaning"]
            changes["preference_agrees"] += old["preference"] == first["preference"]
            changes["acceptability_agrees"] += usable(old) == usable(first)
        else:
            assert before["text"] == old["text"]
        fixed = {}
        for n, name in enumerate(ARMS):
            v = r[name]
            out = lines[5 * i + n]
            assert out["id"] == r["id"] and out["arm"] == name and out["text"] == v["text"]
            if name == "prior":
                continue
            d = docs[4 * i + n]
            t = scores[4 * i + n]
            assert digest(v["text"]) == t["sha256"] and d["text"] == v["text"]
            assert v["document_pct"] == 100 * t["document_score"] and v["label"] == t["verdict"]
            assert v["intervals"] == d["intervals"] and v["scores"] == [
                100 * s for s in t["scores"]
            ]
            for k, (a, b) in enumerate(v["intervals"]):
                start, end = before["intervals"][k]
                if k < n:
                    replacement = v["text"][a:b]
                    assert replacement == fixed.setdefault(k, replacement)
                    assert replacement != before["text"][start:end]
                else:
                    assert v["text"][a:b] == before["text"][start:end]
    for name in ARMS[1:]:
        trial = summary["all"][name]
        good = [r for r in data if usable(r[name])]
        assert len(good) == trial["acceptable"]
        assert (
            sum(r["original"]["document_pct"] - r[name]["document_pct"] >= 1 for r in good)
            == trial["qualified"]
        )
        assert [r["id"] for r in good if r[name]["label"] != "AI"] == trial["good_relabels"]
    cs, _ = extras()
    labels = grades(cs)
    selected = rows(WORK / "selected.jsonl")
    audit = {
        "repeated_single_review": changes,
        "extra_screen_grades": Counter(labels.values()),
        "passed_both_meaning": sum(g.startswith("PP") for g in labels.values()),
        "passed_all": sum(g in ("PPB", "PPT") for g in labels.values()),
        "location_passes": [
            sum(row["chosen"][k]["screened"] for row in selected) for k in range(3)
        ],
        "complete_chain_ids": [r["id"] for r in data if r["three"]["screened"]],
        "new_attempts": len(rows(WORK / "finished.jsonl")),
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    sources = [
        *WORK.glob("*.json*"),
        *WORK.glob("*.log"),
        *OUT.glob("*.*"),
        PRIOR / "selection.jsonl",
        PREVIOUS / "cases.jsonl",
        *OUT.parents[1].joinpath("scripts").glob("multi*.py"),
    ]
    hashes = {
        p.relative_to(WORK.parents[1]).as_posix(): sha(p)
        for p in sorted(sources)
        if p.name != "checksums.json"
    }
    (OUT / "checksums.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print("Validated 220 documents, 275 export rows and all nested edits", changes)


if __name__ == "__main__":
    main()
