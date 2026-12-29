"""Join blinded reviews and frozen detector results. Never infer missing hosted labels."""

import csv
import json
import sys
from collections import Counter
from statistics import median

from open_detector_probe import digest, read
from sentence_outputs import OUT, WORK


def summarize(round_two=False):
    if round_two:
        from sentence_r2_data import OUT as dest
        from sentence_r2_data import WORK as workspace

        arms, cohorts = ("base", "prior", "lora"), ("generated", "control")
        pattern = "pangram.jsonl"
    else:
        dest, workspace = OUT, WORK
        arms, cohorts = ("base", "lora", "demo-base", "demo-lora"), ("insert", "control")
        pattern = "pangram-*.jsonl"
    entries = list(read(workspace / "outputs.jsonl"))
    totals = Counter(r["cohort"] for r in read(workspace / "key.jsonl"))
    assert len(entries) == sum(totals.values()) * len(arms)
    smaug = {r["sha256"]: r for r in read(dest / "smaug.jsonl")}
    roberta = {r["sha256"]: r for r in read(dest / "roberta.jsonl")}
    hosted = {r["sha256"]: r for path in dest.glob(pattern) for r in read(path)}
    assert set(smaug) == set(roberta) == {digest(r["text"]) for r in read(workspace / "docs.jsonl")}
    if round_two:
        for r in read(dest / "screen.jsonl"):
            if r["verdict"] == "AI":
                assert smaug[r["sha256"]] == r and hosted[r["sha256"]]["label"] == "AI"
    ratings = [
        json.loads((workspace / f"rater{i}.json").read_text(encoding="utf-8-sig"))
        for i in (1, 2, 3)
    ]
    ids = {e["blind"] for e in entries if e["decision"] == "edit"}
    assert all(set(j) == ids for j in ratings)
    labels = [["fail", "borderline", "pass"], ["worse", "tie", "better"]]
    reviews = {}
    for key in sorted(ids):
        votes = [j[key] for j in ratings]
        final = [
            names[int(median([names.index(v[k]) for v in votes]))] for k, names in enumerate(labels)
        ]
        reviews[key] = {"fidelity": final[0], "preference": final[1], "votes": votes}
    (dest / "reviews.json").write_text(json.dumps(reviews, indent=2) + "\n")
    print(
        "Unanimous",
        [sum(len({v[i] for v in r["votes"]}) == 1 for r in reviews.values()) for i in range(2)],
    )
    rows = []
    for e in entries:
        a, b = e["key"], e["sha256"]
        assert digest(e["text"]) == b
        assert e["text"] == e["left"] + e["after"] + e["right"]
        assert digest(e["left"] + e["before"] + e["right"]) == a
        row = {k: e.get(k) for k in ("id", "cohort", "arm", "decision", "before", "after", "blind")}
        if round_two:
            row.update({k: e.get(k) for k in ("index", "source", "generator", "key", "sha256")})
        if e["decision"] == "edit":
            row.update({k: reviews[e["blind"]][k] for k in ("fidelity", "preference")})
        else:
            row.update(fidelity="unchanged", preference="unchanged")
        for key, h in (("input", a), ("output", b)):
            row[key + "_smaug"] = smaug[h]["verdict"]
            row[key + "_smaug_score"] = smaug[h]["marked_score"]
            row[key + "_open_pangram"] = roberta[h]["label"]
            row[key + "_open_score"] = roberta[h]["score"]
            row[key + "_truncated"] = roberta[h]["truncated"]
            row[key + "_hosted_pangram"] = hosted.get(h, {}).get("label", "unavailable")
            if round_two:
                row[key + "_smaug_flagged"] = smaug[h]["marked_flagged"]
                row[key + "_hosted_version"] = hosted.get(h, {}).get("version")
                row[key + "_fraction_ai"] = hosted.get(h, {}).get("fraction_ai")
        rows.append(row)
    with (dest / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for cohort in cohorts:
        for arm in arms:
            rs = [r for r in rows if r["cohort"] == cohort and r["arm"] == arm]
            assert len(rs) == totals[cohort]
            changed = [r for r in rs if r["decision"] == "edit"]
            print(
                cohort,
                arm,
                dict(Counter(r["decision"] for r in rs)),
                dict(Counter(r["fidelity"] for r in changed)),
                dict(Counter(r["preference"] for r in changed)),
                "better passes",
                sum(r["preference"] == "better" and r["fidelity"] == "pass" for r in changed),
            )
            for label in ("smaug_score", "open_score"):
                ds = [r["output_" + label] - r["input_" + label] for r in changed]
                if ds:
                    print(label, "down", sum(x < 0 for x in ds), "median", round(median(ds), 7))
            print(
                "Smaug",
                dict(Counter((r["input_smaug"], r["output_smaug"]) for r in rs)),
                "Open",
                dict(Counter((r["input_open_pangram"], r["output_open_pangram"]) for r in rs)),
                "Hosted",
                dict(Counter(r["output_hosted_pangram"] for r in rs)),
            )
    return rows


if __name__ == "__main__":
    summarize(round_two="--round-two" in sys.argv)
