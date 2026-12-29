"""Compare selection policies on matched passages and independent locked reviews."""

import csv
import json
import math
import random
from collections import Counter
from statistics import mean, median

from choice_select import OUT, SEED, WORK, baseline, histories, scores, select
from scale_screen import rows, save, sha
from sentence_r2_view import review


def join_votes():
    prior = histories()
    novel = rows(WORK / "novel.jsonl")
    ids = {r["blind"] for r in novel}
    assert len(ids) == len(novel) and ids.isdisjoint(prior)
    batch = []
    for i in range(1, 4):
        judge = json.loads((WORK / f"new{i}.json").read_text(encoding="utf-8-sig"))
        assert set(judge) == ids
        batch.append(judge)
    votes = {h: review(saved[1]) for h, saved in prior.items()}
    for h in ids:
        votes[h] = review([j[h] for j in batch])
    return votes


def arm_summary(data, key):
    picks = [x[key] for x in data if x[key]]
    verdicts = Counter(p["label"] for p in picks)
    all_scores = [(r[key]["pct"] if r[key] else r["original_pct"]) for r in data]
    return {
        "total": len(data),
        "edits": len(picks),
        "no_pick": len(data) - len(picks),
        "meaning": Counter(p["meaning"] for p in picks),
        "prose": Counter(p["preference"] for p in picks),
        "verdicts": verdicts,
        "mean_picked": mean(p["pct"] for p in picks) if picks else None,
        "mean_full_with_original": mean(all_scores),
        "mean_change_pp": mean(
            p - r["original_pct"] for r, p in zip(data, all_scores, strict=True)
        ),
        "median_change_pp": median(
            p - r["original_pct"] for r, p in zip(data, all_scores, strict=True)
        ),
        "faithful_drop": sum(p["meaning"] == "pass" and p["drop_pp"] >= 0.1 for p in picks),
        "faithful_prose": sum(p["meaning"] == "pass" and p["preference"] != "worse" for p in picks),
        "qualified": sum(p["qualified"] for p in picks),
        "faithful_relabel": sum(p["label"] != "AI" and p["meaning"] == "pass" for p in picks),
        "good_relabel": sum(
            p["label"] != "AI" and p["meaning"] == "pass" and p["preference"] != "worse"
            for p in picks
        ),
        "faithful_human": sum(p["label"] == "Human" and p["meaning"] == "pass" for p in picks),
        "still_flagged": sum(p["flagged"] for p in picks),
        "distinct_ids": [x["id"] for x in data if x[key] and x[key]["qualified"]],
    }


def paired(data, key):
    def success(r, arm):
        return bool(r[arm] and r[arm]["qualified"])

    ok = [r for r in data if r[key] and r["best"]]
    diff = [r["best"]["pct"] - r[key]["pct"] for r in ok]
    rng = random.Random(SEED)
    means = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(10000))
    win = [r["id"] for r in data if success(r, "best") and not success(r, key)]
    loss = [r["id"] for r in data if not success(r, "best") and success(r, key)]
    n = len(win) + len(loss)
    # Exact two-sided paired test of qualification, no-picks count as misses.
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(len(win), len(loss)) + 1)) / (2**n))
    return {
        "both_picked": len(ok),
        "same_text": sum(x[key]["hash"] == x["best"]["hash"] for x in ok),
        "mean_delta_pp": mean(diff),
        "median_delta_pp": median(diff),
        "bootstrap_95_pp": [means[249], means[9749]],
        "lower_by_0.10": sum(d <= -0.1 for d in diff),
        "higher_by_0.10": sum(d >= 0.1 for d in diff),
        "qualified_gains": win,
        "qualified_losses": loss,
        "exact_p": p,
        "transitions": Counter(r[key]["meaning"] + " to " + r["best"]["meaning"] for r in ok),
    }


def export(data, selections, by):
    keys = ["first", "live", "earliest", "best4", "best8", "budget16", "best"]
    overview = {k: arm_summary(data, k) for k in keys}
    overview["original_mean"] = mean(r["original_pct"] for r in data)
    overview["original_labels"] = Counter(r["original_label"] for r in data)
    overview["paired_vs"] = {k: paired(data, k) for k in keys[:-1]}
    overview["candidates"] = sum(r["valid"] for r in data)
    overview["passed_filter"] = sum(r["passed"] for r in data)
    overview["median_passed"] = median(r["passed"] for r in data)
    overview["coverage_by_k"] = {
        k: sum(row["passes_at"][k] > 0 for row in selections) for k in ("1", "4", "8", "16")
    }
    overview["filter_votes"] = Counter(
        candidate["filter"] for row in selections for candidate in row["variants"]
    )
    overview["candidate_verdicts"] = {
        group: Counter(
            by[v["hash"]]["verdict"]
            for row in selections
            for v in row["variants"]
            if (v["filter"] == "PP") == accepted
        )
        for group, accepted in [("passed", True), ("screened_out", False)]
    }
    overview["candidate_relabels"] = [
        {
            "id": row["id"],
            "after": v["after"],
            "filter": v["filter"],
            "marked_pct": v["pct"],
            "label": by[v["hash"]]["verdict"],
        }
        for row in selections
        for v in row["variants"]
        if by[v["hash"]]["verdict"] != by[row["key"]]["verdict"]
    ]
    overview["unchanged_first"] = sum(r["first"]["hash"] == r["live"]["hash"] for r in data)
    (OUT / "summary.json").write_text(json.dumps(overview, indent=2, allow_nan=False) + "\n")
    table = []
    for r in data:
        line = {
            f: r[f]
            for f in ("id", "source", "before", "original_pct", "original_label", "valid", "passed")
        }
        for k in keys:
            for f in (
                "after",
                "pct",
                "label",
                "meaning",
                "preference",
                "drop_pp",
                "qualified",
                "draw",
            ):
                line[k + "_" + f] = r[k][f] if r[k] else None
        table.append(line)
    with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(
        {
            k: {
                f: overview[k][f]
                for f in ("edits", "meaning", "qualified", "mean_full_with_original")
            }
            for k in keys
        }
    )


def main():
    xs, _ = baseline()
    by = scores()
    selections, signatures = select()
    ratings = join_votes()
    data = []
    for c, s in zip(xs, selections, strict=True):
        assert c["id"] == s["id"] and c["key"] == s["key"]
        b = by[c["key"]]
        r = {k: c[k] for k in ("id", "source", "before", "left", "right")}
        r.update(
            original_pct=b["marked_score"] * 100,
            original_label=b["verdict"],
            passed=s["passed"],
            valid=s["valid"],
        )
        for name, v in s["arms"].items():
            if v is None:
                r[name] = None
                continue
            vote = ratings[v["blind"]]
            score = by[v["hash"]]
            delta = r["original_pct"] - v["pct"]
            r[name] = {
                "hash": v["hash"],
                "after": v["after"],
                "draw": v["draw"],
                "pct": v["pct"],
                "label": score["verdict"],
                "flagged": score["marked_flagged"],
                "drop_pp": delta,
                "meaning": vote["meaning"],
                "preference": vote["preference"],
                "reasons": [t[2] for t in vote["votes"]],
                "votes": vote["votes"],
                "qualified": vote["meaning"] == "pass"
                and vote["preference"] != "worse"
                and delta >= 0.10,
            }
        candidates = [v for v in s["variants"] if v["filter"] == "PP"]
        if not candidates:
            assert r["best"] is None
        else:
            assert (
                r["best"]["hash"]
                == min(candidates, key=lambda obj: (obj["pct"], obj["draw"]))["hash"]
            )
        data.append(r)
    save(OUT / "cases.jsonl", data)
    export(data, selections, by)
    for name in (
        "attempts.jsonl",
        "index.jsonl",
        "selection.jsonl",
        "novel.jsonl",
        "documents.jsonl",
        "new1.json",
        "new2.json",
        "new3.json",
    ):
        signatures[name] = sha(WORK / name)
    for name in ("smaug.jsonl", "cases.jsonl", "comparison.csv", "summary.json", "generation.json"):
        signatures[name] = sha(OUT / name)
    (OUT / "checksums.json").write_text(json.dumps(signatures, indent=2) + "\n")


if __name__ == "__main__":
    main()
