"""Compare matched writing and detection outcomes without reranking after review."""

import csv
import json
import sys
from collections import Counter

from choice_report import arm_summary, join_votes, paired
from choice_select import REV, digest, rows, save, scores, sha
from joint_packets import INPUT, OUT, PRIOR, WORK, original
from joint_select import CONTROL, PICKS, REFS, editorial_screen, lock, read_json
from sentence_r2_view import review

ARMS = CONTROL + PICKS + REFS


def verified_scores():
    base = scores()
    extra = {}
    file = OUT / "smaug.jsonl"
    docs = rows(WORK / "documents.jsonl")
    assert f"DONE {len(docs)} {sha(file)}" in (WORK / "scores.log").read_text(encoding="utf8")
    for d, t in zip(docs, rows(file), strict=True):
        h = digest(d["text"])
        assert h == t["sha256"] and h not in extra and t["revision"] == REV
        assert not t["short"] and not t["truncated"] and 0 <= t["marked_score"] <= 1
        extra[h] = t
    shared = set(base) & set(extra)
    assert len(shared) >= 110
    assert all(base[h] == extra[h] for h in shared)
    print("Reproduced scores exactly", len(shared), "of", len(extra), "in second pass")
    return base | extra


def gather_votes():
    prior = join_votes()
    blind = {r["blind"] for r in rows(WORK / "novel.jsonl")}
    assert blind.isdisjoint(prior)
    judges = [read_json(WORK / f"final{i}.json") for i in (1, 2, 3)]
    for judge in judges:
        assert set(judge) == blind
        assert all(len(t) == 3 and t[2].strip() for t in judge.values())
    return prior | {k: review([j[k] for j in judges]) for k in blind}


def measure(data, key):
    a = arm_summary(data, key)
    ps = [x[key] for x in data if x[key]]
    valid = [v for v in ps if v["meaning"] == "pass" and v["preference"] != "worse"]
    a["faithful_better"] = sum(v["preference"] == "better" for v in valid)
    a["qualifying_by_minimum_pp"] = {
        str(t): sum(v["drop_pp"] >= t for v in valid) for t in [0.10, 0.50, 1, 5]
    }
    a["one_point"] = [
        r["id"] for r in data if (p := r[key]) and p["qualified"] and p["drop_pp"] >= 1
    ]
    a["flag_changes"] = [r["id"] for r in data if r[key] and r[key]["label"] != r["original_label"]]
    a["mean_if_only_usable"] = sum(
        r[key]["pct"]
        if r[key] and r[key]["meaning"] == "pass" and r[key]["preference"] != "worse"
        else r["original_pct"]
        for r in data
    ) / len(data)
    return a


def assemble():
    lock()
    by = verified_scores()
    xs, _ = original()
    grades = editorial_screen(xs)
    choices = rows(WORK / "selection.jsonl")
    votes = gather_votes()
    results = []
    for c, s in zip(xs, choices, strict=True):
        assert c["key"] == s["key"] and c["id"] == s["id"]
        original_score = by[c["key"]]
        r = {k: c[k] for k in ("id", "source", "before", "left", "right")}
        r.update(
            original_pct=original_score["marked_score"] * 100,
            original_label=original_score["verdict"],
        )
        assert r["original_label"] == "AI"
        for name in ARMS:
            v = s["choices"][name]
            if not v:
                r[name] = None
                continue
            score = by[v["hash"]]
            final = votes[v["blind"]]
            pct = 100 * score["marked_score"]
            delta = r["original_pct"] - pct
            r[name] = {
                **v,
                **final,
                "reasons": [x[2] for x in final["votes"]],
                "pct": pct,
                "label": score["verdict"],
                "flagged": score["marked_flagged"],
                "drop_pp": delta,
                "qualified": final["meaning"] == "pass"
                and final["preference"] != "worse"
                and delta >= 0.10,
            }
        results.append(r)
    overview = {key: measure(results, key) for key in ARMS}
    old = read_json(PRIOR / "summary.json")
    for key in CONTROL:
        for field in (
            "edits",
            "meaning",
            "prose",
            "faithful_prose",
            "qualified",
            "mean_full_with_original",
            "distinct_ids",
        ):
            assert overview[key][field] == old[key][field]
    overview["original_mean"] = old["original_mean"]
    overview["screen"] = Counter(grades.values())
    overview["paired_prose16_vs"] = {
        key: paired([{**r, "selected": r[key], "best": r["prose16"]} for r in results], "selected")
        for key in ("first", "earliest", "best", "prose8", "minimum")
    }
    save(OUT / "cases.jsonl", results)
    (OUT / "summary.json").write_text(json.dumps(overview, indent=2, allow_nan=False) + "\n")
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "source",
                "original",
                "original_score_pct",
                "strategy",
                "replacement",
                "meaning",
                "prose",
                "score_pct",
                "drop_pp",
                "document_verdict",
                "qualified",
                "qualified_one_point",
            ]
        )
        for r in results:
            for key in ARMS:
                v = r[key]
                writer.writerow(
                    [
                        r["id"],
                        r["source"],
                        r["before"],
                        r["original_pct"],
                        key,
                        *(
                            [
                                v["after"],
                                v["meaning"],
                                v["preference"],
                                v["pct"],
                                v["drop_pp"],
                                v["label"],
                                v["qualified"],
                                v["qualified"] and v["drop_pp"] >= 1,
                            ]
                            if v
                            else [
                                "",
                                "",
                                "",
                                r["original_pct"],
                                0,
                                r["original_label"],
                                False,
                                False,
                            ]
                        ),
                    ]
                )
    files = [
        *WORK.glob("*.json*"),
        OUT / "smaug.jsonl",
        OUT / "cases.jsonl",
        OUT / "comparison.csv",
        OUT / "summary.json",
        INPUT / "selection.jsonl",
        PRIOR / "smaug.jsonl",
        OUT / "PLAN.md",
    ]
    (OUT / "checksums.json").write_text(
        json.dumps({str(p.relative_to(WORK.parents[1])): sha(p) for p in sorted(files)}, indent=2)
        + "\n"
    )
    for key in ARMS:
        a = overview[key]
        print(
            key,
            a["edits"],
            dict(a["meaning"]),
            a["faithful_prose"],
            a["qualified"],
            len(a["one_point"]),
            a["good_relabel"],
            round(a["mean_full_with_original"], 3),
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        verified_scores()
    else:
        assemble()
