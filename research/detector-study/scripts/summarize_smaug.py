"""Check the frozen input identities and score sentence localization entirely offline."""

import csv
import hashlib
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from open_detector_probe import RESULTS, digest, read
from smaug_inputs import frozen
from smaug_setup import MODEL, REV


def main():
    folder = RESULTS / "smaug-1217"
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["model"] == MODEL and meta["revision"] == REV
    assert hashlib.sha256((folder / "scores.jsonl").read_bytes()).hexdigest() == meta["scores"]
    cases = frozen()
    assert meta["inputs"] == digest("".join(json.dumps(r["text"]) + "\n" for r in cases))
    pairs = {}
    counts = Counter()
    positives = []
    for case, rec in zip(cases, read(folder / "scores.jsonl"), strict=True):
        assert digest(case["text"]) == rec["sha256"]
        assert rec["short"] is False and rec["truncated"] is False
        assert rec["words"] >= 50 and 0 < rec["tokens"] < 12000
        spans = rec["segments"]
        assert spans[0]["start"] == 0 and spans[-1]["end"] == rec["chars"]
        assert all(a["end"] == b["start"] for a, b in itertools.pairwise(spans))
        assert all(s["label"] in ("ai_assisted", "ai_generated", "human") for s in spans)
        if case["cohort"] == "pure":
            positives.append(rec["verdict"])
            continue
        raw = [
            list(m.span())
            for m in re.finditer(r"\S.*?(?:[.!?]+(?=\s|$)|\Z)", case["text"], re.DOTALL)
        ]
        assert len(raw) == len(rec["sentences"])
        assert all(
            0 <= s[k] <= 1.00001
            for s in rec["sentences"]
            for k in ("assisted", "nonhuman", "unadjusted")
        )
        flags = [s for s in spans if s["label"] != "human"]
        marked = sum(s["end"] - s["start"] for s in flags)
        r = {
            "id": case["id"],
            "verdict": rec["verdict"],
            "marked": marked,
            "n": len(raw),
            "sentences": rec["sentences"],
        }
        if case["cohort"] == "insert":
            target = raw.index(case["interval"])
            a, b = rec["sentences"][target]["interval"]
            counts["offset_shift"] += [a, b] != case["interval"]
            hit = sum(max(0, min(b, s["end"]) - max(a, s["start"])) for s in flags)
            r.update(target=target, hit=hit, target_chars=b - a)
            counts["overlap"] += bool(hit)
            counts["majority"] += hit >= (b - a) / 2
            counts["iou_50"] += hit / (marked + b - a - hit) >= 0.5
            counts["chars_correct"] += hit
            counts["chars_marked"] += marked
            counts["chars_target"] += b - a
            counts["uniform_expected"] += 1 / len(raw)
            counts["middle"] += target == len(raw) // 2
            for key in ("nonhuman", "assisted", "unadjusted"):
                scores = [s[key] for s in r["sentences"]]
                rank = sorted(range(len(raw)), key=lambda i: -scores[i]).index(target) + 1
                counts[key + "_first"] += rank == 1
                counts[key + "_top3"] += rank <= 3
                r[key + "_rank"] = rank
        else:
            counts["clean_flagged"] += bool(marked)
        pairs.setdefault(case["id"], {})[case["cohort"]] = r
    assert len(pairs) == 32 and len(positives) == 8
    transitions = Counter()
    table = []
    target_changes = []
    other_changes = []
    for uid, pair in sorted(pairs.items()):
        ctrl, test = pair["control"], pair["insert"]
        assert ctrl["n"] == test["n"]
        transitions[ctrl["verdict"], test["verdict"]] += 1
        i = test["target"]
        a, b = test["sentences"][i]["interval"]
        counts["target_increased"] += (
            test["sentences"][i]["nonhuman"] > ctrl["sentences"][i]["nonhuman"]
        )
        # This comparison requires the original. It cannot be used for a lone draft.
        differences = [
            new["nonhuman"] - old["nonhuman"]
            for old, new in zip(ctrl["sentences"], test["sentences"], strict=True)
        ]
        others = differences[:i] + differences[i + 1 :]
        target_changes.append(differences[i])
        other_changes.extend(others)
        counts["above_other_median"] += differences[i] > median(others)
        before = [s["nonhuman"] for s in ctrl["sentences"]]
        after = [s["nonhuman"] for s in test["sentences"]]
        counts["control_first"] += before.index(max(before)) == i
        counts["same_winner"] += before.index(max(before)) == after.index(max(after))
        counts["already_first"] += before.index(max(before)) == i and test["nonhuman_rank"] == 1
        counts["middle_three"] += abs(i - len(before) // 2) <= 1
        delta_rank = sorted(range(len(differences)), key=lambda j: -differences[j]).index(i) + 1
        counts["paired_increase_first"] += delta_rank == 1 and differences[i] > 0
        counts["paired_largest_absolute"] += abs(differences[i]) == max(map(abs, differences))
        counts["off_target_flag"] += test["marked"] - test["hit"] > 2
        counts["top3_uniform_expected"] += min(3, test["n"]) / test["n"]
        table.append(
            {
                "id": uid,
                "sentences": test["n"],
                "target_index": i,
                "control": ctrl["verdict"],
                "control_marked": ctrl["marked"],
                "edited": test["verdict"],
                "marked": test["marked"],
                "target_chars": b - a,
                "overlap_chars": test["hit"],
                "rank": test["nonhuman_rank"],
                "control_score": ctrl["sentences"][i]["nonhuman"],
                "edited_score": test["sentences"][i]["nonhuman"],
                "increase_rank": delta_rank,
            }
        )
    print(meta)
    print("Generated checks", Counter(positives))
    print("Control -> insert", transitions)
    print(dict(counts))
    print("Paired rows", len(table))
    for name, changes in (("Target", target_changes), ("Unchanged", other_changes)):
        print(
            name,
            "increased",
            sum(d > 0 for d in changes),
            "of",
            len(changes),
            "median change",
            median(changes),
        )
    return table


if __name__ == "__main__":
    table = main()
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open("x", encoding="ascii", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
