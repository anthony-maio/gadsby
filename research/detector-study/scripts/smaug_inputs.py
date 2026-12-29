"""Reconstruct the frozen 32 pairs and eight generated controls. Export text only."""

import json
import random
import sys
from pathlib import Path

from open_detector_probe import RESULTS, digest, read, samples


def frozen():
    inputs = list(samples())
    saved = read(RESULTS / "open-probe/ouroboros.jsonl")
    for raw, result in zip(inputs, saved, strict=True):
        assert (raw["cohort"], raw["id"], digest(raw["text"])) == (
            result["cohort"],
            result["id"],
            result["sha256"],
        )
    pairs = [r for r in inputs if r["cohort"] in {"control", "insert"}]
    assert len(pairs) == 64 and len({r["group"] for r in pairs}) == 32
    for key in ("fresh_claude_scored", "fresh_qwen_scored"):
        extra = [r for r in inputs if r.get("source") == key and len(r["text"].split()) >= 50][:4]
        assert len(extra) == 4 and all(r["truth"] == "AI" for r in extra)
        pairs.extend(extra)
    assert len({digest(r["text"]) for r in pairs}) == 72
    random.Random(1217).shuffle(pairs)
    return pairs


if __name__ == "__main__":
    output = Path(sys.argv[1])
    with output.open("x", encoding="utf-8") as f:
        for row in frozen():
            f.write(json.dumps(row["text"]) + "\n")
    print("Input SHA-256", digest(output.read_text(encoding="utf-8")))
