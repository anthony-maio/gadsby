"""Build a standalone local review page with the exact inputs, outputs, and rating reasons."""

import csv
import json
from pathlib import Path

from sentence_outputs import OUT, WORK, read


def main():
    template = Path(__file__).with_name("sentence_review.html").read_text(encoding="utf8")
    raw = {
        arm: {r["key"]: r["raw"] for r in read(OUT / f"{arm}.jsonl")}
        for arm in ("base", "lora", "demo-base", "demo-lora")
    }
    meta = {(r["id"], r["cohort"], r["arm"]): r for r in read(WORK / "outputs.jsonl")}
    votes = json.loads((OUT / "reviews.json").read_text())
    with (OUT / "comparison.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 256
    for r in rows:
        data = meta[r["id"], r["cohort"], r["arm"]]
        if r["blind"]:
            r["votes"] = votes[r["blind"]]["votes"]
        r.update(raw=raw[r["arm"]][data["key"]], left=data["left"], right=data["right"])
    body = json.dumps(rows).replace("<", r"\u003c")
    (OUT / "review.html").write_text(template.replace("__ROWS__", body), encoding="utf8")


if __name__ == "__main__":
    main()
