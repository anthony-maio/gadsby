"""Check each accepted path against the exact score cache and export reviewed texts."""

import csv
import json
from collections import Counter
from statistics import mean

from adaptive_gate import FLOORS, load_scores
from adaptive_pool import OUT, PREVIOUS, WORK, compose
from choice_select import digest, rows, save, sha
from multi_report import usable


def main():
    data = rows(OUT / "cases.jsonl")
    by = load_scores(3)
    pool = rows(WORK / "pool.jsonl")
    assert len(data) == len(pool) == len({r["id"] for r in data}) == 55
    assert all(x == by[x["sha256"]] for x in rows(PREVIOUS / "final-scores.jsonl"))
    summary = json.loads((OUT / "summary.json").read_bytes())
    audit = {}
    for policy, margin in FLOORS.items():
        accepted = 0
        released = []
        for stage in (1, 2, 3):
            labels = [
                json.loads((WORK / f"screen{stage}{j}.json").read_text(encoding="utf-8-sig"))
                for j in "ab"
            ]
            ledger = [q for q in rows(WORK / f"ledger{stage}.jsonl") if q["policy"] == policy]
            assert len(ledger) == 55
            for q, r, c in zip(ledger, data, pool, strict=True):
                assert r["id"] == q["id"] == c["id"]
                v = r[policy]
                s = v["steps"][stage - 1]
                current = q["state"]["picks"]
                assert not any(current[stage - 1 :])
                doc = compose(c, current)
                h = digest(doc["text"])
                assert h == s["parent"]
                assert h == (r["original"]["hash"] if stage == 1 else v["steps"][stage - 2]["hash"])
                before = by[h]["document_score"] * 100
                ranked = []
                lower = 0
                for j, alt in enumerate(c["options"][stage - 1], 1):
                    assert alt["grade"] in ("PPB", "PPT")
                    picks = current.copy()
                    picks[stage - 1] = j
                    trial = digest(compose(c, picks)["text"])
                    pct = by[trial]["document_score"] * 100
                    if pct >= before or before - pct < margin:
                        continue
                    lower += 1
                    bid = digest("adaptive:" + h + ":" + trial)[:14]
                    if all(votes[bid] == "P" for votes in labels):
                        ranked.append((pct, alt["grade"] != "PPB", alt["draw"], trial))
                assert (
                    lower == s["lower"]
                    and len(ranked) == s["passed"]
                    and bool(ranked) == s["accepted"]
                )
                assert s["hash"] == (min(ranked)[3] if ranked else h)
                assert (
                    s["before_pct"] == before
                    and s["after_pct"] == by[s["hash"]]["document_score"] * 100
                )
                if ranked:
                    accepted += 1
                if stage == 3:
                    assert v["hash"] == s["hash"] == digest(v["text"])
                    assert v["count"] == sum(x["accepted"] for x in v["steps"])
                    assert v["qualified"] == (usable(v) and v["drop_pp"] >= 1)
                    chosen = v if usable(v) else r["original"]
                    if chosen["count"]:
                        assert chosen["document_pct"] < r["original"]["document_pct"]
                    released.append(
                        {
                            "id": r["id"],
                            "text": chosen["text"],
                            "edited": bool(chosen["count"]),
                            "changed_slots": chosen["changed_slots"],
                            "label": chosen["label"],
                            "document_pct": chosen["document_pct"],
                            "original_pct": r["original"]["document_pct"],
                        }
                    )
        stats = summary[policy]
        assert accepted == stats["accepted_steps"]
        assert sum(row["edited"] for row in released) == stats["acceptable"]
        assert mean(row["document_pct"] for row in released) == stats["accepted_only_mean"]
        save(OUT / f"reviewed-{policy}.jsonl", released)
        audit[policy] = {
            "steps_checked": 165,
            "accepted_steps": accepted,
            "reviewed_edits": stats["acceptable"],
            "reviewed_mean": stats["accepted_only_mean"],
            "reviewed_labels": Counter(row["label"] for row in released),
        }
    for path in ["comparison.csv", "decisions.csv"]:
        with (OUT / path).open(encoding="utf-8-sig") as stream:
            assert len(list(csv.DictReader(stream))) == 330
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    files = [
        *WORK.glob("*.json*"),
        *WORK.glob("*.log"),
        *OUT.glob("*.*"),
        *OUT.parents[1].joinpath("scripts").glob("adaptive*.py"),
        PREVIOUS / "final-scores.jsonl",
        PREVIOUS / "cases.jsonl",
    ]
    sig = {
        p.relative_to(WORK.parents[1]).as_posix(): sha(p)
        for p in sorted(files)
        if p.name != "checksums.json"
    }
    (OUT / "checksums.json").write_text(json.dumps(sig, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    main()
