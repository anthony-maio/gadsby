"""Check whether pre-vote token probabilities locate the known replacement sentence."""

import json
import os
import re
from pathlib import Path

from open_detector_probe import MODELS, RESULTS, samples


def main():
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    from ouroboros.infer.postprocess import postprocess
    from ouroboros.infer.predict import Predictor

    repo, revision = MODELS["ouroboros"]
    path = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / revision
    )
    model = Predictor.from_pretrained(path, device="cuda")
    records = []
    for r in samples():
        if r["cohort"] != "insert":
            continue
        doc, _ = model.observe(r["text"])
        pred = postprocess(doc, model.calibrator, model.cfg.postprocess)
        prob = pred.token_marginals[:, 1:].sum(axis=1)
        offsets = [
            list(m.span()) for m in re.finditer(r"\S.*?(?:[.!?]+(?=\s|$)|\Z)", doc.text, re.DOTALL)
        ]
        sentence_scores = []
        for lo, hi in offsets:
            values = [
                float(p)
                for (a, b), p in zip(doc.offsets, prob, strict=True)
                if lo <= (a + b) / 2 < hi
            ]
            sentence_scores.append(sum(values) / len(values) if values else 0)
        target = offsets.index(r["interval"])
        assert 0 < target < len(offsets) - 1
        records.append({"id": r["id"], "target": target, "scores": sentence_scores})
    with (RESULTS / "open-probe/sentences.jsonl").open("x", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
