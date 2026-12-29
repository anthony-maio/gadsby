"""Recover exact Pangram scores. --scan adds missing edited generated passages only."""

import argparse
import json
from collections import Counter

from open_detector_probe import digest, read
from sentence_pangram import _load_cache, scan
from sentence_r2_data import OUT, WORK, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", action="store_true")
    args = parser.parse_args()
    cache = _load_cache()
    cases = list(read(WORK / "key.jsonl"))
    rows = list(read(WORK / "outputs.jsonl")) if (WORK / "outputs.jsonl").exists() else []
    originals = {r["key"]: r["left"] + r["before"] + r["right"] for r in cases}
    targets = {**originals, **{r["sha256"]: r["text"] for r in rows}}
    if rows:
        # Keep the research controls out of any third-party comparison.
        ids = {r["key"] for r in cases if r["cohort"] == "generated"}
        ids.update(r["sha256"] for r in rows if r["cohort"] == "generated")
        assert len(rows) == 3 * len(cases)
        write(
            "generated-only.jsonl",
            [
                {"sha256": h, "text": targets[h], "interval": r["interval"]}
                for r in read(WORK / "docs.jsonl")
                if (h := digest(r["text"])) in ids
            ],
        )
    scored = {}
    for key, text in targets.items():
        assert digest(text) == key
        if key in cache:
            result = cache[key]
            assert result["stage"] == "STAGE_SUCCESS" and result["text"] == text
            scored[key] = {
                "sha256": key,
                "version": result["version"],
                "label": result["prediction_short"],
                "fraction_ai": result["fraction_ai"],
                "fraction_ai_assisted": result["fraction_ai_assisted"],
            }
    for case in cases:
        if case["cohort"] == "generated":
            cached = scored[case["key"]]
            assert cached["version"] == "4.1" and cached["label"] == "AI"
    todo = list(
        dict.fromkeys(
            r["sha256"]
            for model in ("lora", "prior", "base")
            for r in rows
            if r["cohort"] == "generated" and r["arm"] == model and r["sha256"] not in scored
        )
    )
    print(len(todo), "missing generated outputs before scan")
    if args.scan:
        assert rows
        for key in todo:
            try:
                item = scan(targets[key])
            except RuntimeError as exc:
                if "HTTP 402" not in str(exc):
                    raise
                print("HTTP 402 on", key, "stopping new calls")
                (OUT / "hosted-status.json").write_text(
                    json.dumps(
                        {
                            "http_status": 402,
                            "sha256": key,
                            "insufficient_credits": "insufficient credits" in str(exc).lower(),
                        }
                    )
                    + "\n"
                )
                break
            assert item["sha256"] == key
            scored[key] = {k: v for k, v in item.items() if k != "windows"}
        else:
            (OUT / "hosted-status.json").write_text(json.dumps({"complete_generated": True}) + "\n")
    with (OUT / "pangram.jsonl").open("w", encoding="utf8", newline="\n") as file:
        for k in sorted(scored):
            file.write(json.dumps(scored[k]) + "\n")
    print("Hosted", Counter((x["label"], x["version"]) for x in scored.values()))
    print("Generated outputs still missing", len(set(todo) - set(scored)))
    print(
        "Words across all unique generated inputs and outputs",
        sum(
            len(targets[h].split())
            for h in {r["sha256"] for r in rows if r["cohort"] == "generated"}
            | {r["key"] for r in cases if r["cohort"] == "generated"}
        ),
    )


if __name__ == "__main__":
    main()
