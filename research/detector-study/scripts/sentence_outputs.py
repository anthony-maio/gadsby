"""Apply the frozen sentence edits and make a blinded, deduplicated review file."""

import json
import random
import re
import sys
from collections import Counter

from open_detector_probe import RESULTS, digest, read
from sentence_candidates import WORK, write
from smaug_inputs import frozen

OUT = RESULTS / "sentence-sft-1217"


def parse(row, old, left, right):
    text = row["raw"].strip()
    if not row["ended"] or not text:
        return old, "invalid"
    if text.upper().rstrip(".") == "KEEP":
        return old, "keep"
    if text == old:
        return old, "copy"
    if re.search(
        r"</?(edit|think)>|<\||^(no (edits?|changes?) (needed|necessary)|here('s| is) (the|a) )",
        text,
        re.IGNORECASE,
    ):
        return old, "invalid"
    # Count boundary failures separately. A few replies continue into neighboring text.
    if ("\n" in text and "\n" not in old) or len(text.split()) > max(
        len(old.split()) + 8, 1.5 * len(old.split())
    ):
        return old, "scope"
    for context in (left.split()[-4:], right.split()[:4]):
        if len(context) == 4 and " ".join(context) in text and " ".join(context) not in old:
            return old, "scope"
    return text, "edit"


def apply(round_two=False):
    if round_two:
        from sentence_r2_data import OUT as dest
        from sentence_r2_data import WORK as workspace
        from sentence_r2_data import write as save

        arms = ("base", "prior", "lora")
    else:
        dest, workspace, save = OUT, WORK, write
        arms = ("base", "lora", "demo-base", "demo-lora")
    meta = json.loads((dest / "run.json").read_text())
    for name in ("train", "eval"):
        assert (
            digest((workspace / (name + ".jsonl")).read_text(encoding="utf8"))
            == meta[name + "_hash"]
        )
    cases = {r["key"]: r for r in read(workspace / "key.jsonl")}
    assert len(cases) == meta["eval"]
    if round_two:
        assert {k for k, c in cases.items() if c["cohort"] == "generated"} == {
            r["sha256"] for r in read(dest / "screen.jsonl") if r["verdict"] == "AI"
        }
    else:
        assert set(cases) == {digest(r["text"]) for r in frozen() if r["cohort"] != "pure"}
    outputs = []
    unique = {}
    originals = {}
    for arm in arms:
        raw = list(read(dest / (arm + ".jsonl")))
        assert len(raw) == len(cases) and {r["key"] for r in raw} == set(cases)
        for result in raw:
            case = cases[result["key"]]
            before = case["before"]
            l, r = case["left"], case["right"]
            text, decision = parse(result, before, l, r)
            assert digest(l + before + r) == case["key"]
            full = l + text + r
            assert full[: len(l)] == l and full[len(l) + len(text) :] == r
            item = {
                **case,
                "arm": arm,
                "decision": decision,
                "text": full,
                "after": text,
                "sha256": digest(full),
                "interval": [len(l), len(l) + len(text)],
            }
            originals[case["key"]] = l + before + r
            if decision == "edit":
                blind = digest("edit-review-1217:" + case["key"] + ":" + text)[:10]
                item["blind"] = blind
                unique[blind] = {
                    "blind": blind,
                    "before": before,
                    "after": text,
                    "left": l,
                    "right": r,
                }
            outputs.append(item)
    rng = random.Random(144)
    review = list(unique.values())
    rng.shuffle(review)
    save("blind.jsonl", review)
    save("outputs.jsonl", outputs)
    texts = list(dict.fromkeys([*originals.values(), *(r["text"] for r in outputs)]))
    rng.shuffle(texts)
    spans = {r["sha256"]: r["interval"] for r in outputs}
    for k, case in cases.items():
        start = len(case["left"])
        spans[k] = [start, start + len(case["before"])]
    save("docs.jsonl", [{"text": t, "interval": spans[digest(t)]} for t in texts])
    print(len(texts), "unique passages,", len(review), "changed pairs to review")
    with (dest / "outcomes.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for row in outputs:
            f.write(
                json.dumps({k: v for k, v in row.items() if k not in ("left", "right", "text")})
                + "\n"
            )
    print(Counter((r["arm"], r["cohort"], r["decision"]) for r in outputs))


if __name__ == "__main__":
    apply(round_two="--round-two" in sys.argv)
