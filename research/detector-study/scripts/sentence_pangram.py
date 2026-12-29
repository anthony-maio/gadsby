"""Score the complete passages with an independent, private Pangram scan."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from open_detector_probe import RESULTS, digest, read
from sentence_candidates import WORK
from smaug_inputs import frozen

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from detect.pangram_client import _load_cache, classify


def scan(text):
    result = classify(text)
    if result.get("stage") != "STAGE_SUCCESS" or result["text"] != text:
        raise ValueError("Mismatched or failed response")
    return {
        "sha256": digest(text),
        "version": result["version"],
        "label": result["prediction_short"],
        "fraction_ai": result["fraction_ai"],
        "fraction_ai_assisted": result["fraction_ai_assisted"],
        "windows": [
            {
                k: w.get(k)
                for k in (
                    "label",
                    "start_index",
                    "end_index",
                    "class_probabilities",
                    "ai_assistance_score",
                    "is_humanized",
                    "humanizer_score",
                )
            }
            for w in result["windows"]
        ],
    }


def main():
    mode = sys.argv[1]
    if mode == "complete":
        # The optional hosted follow-up prioritizes matched pairs before controls.
        pairs = list(read(WORK / "outputs.jsonl"))
        assert len(pairs) == 256
        texts = []
        for cohort in ("insert", "control"):
            for arm in ("lora", "demo-lora", "demo-base", "base"):
                for row in pairs:
                    if row["cohort"] == cohort and row["arm"] == arm:
                        texts.extend((row["left"] + row["before"] + row["right"], row["text"]))
        assert set(texts) == {row["text"] for row in read(WORK / "docs.jsonl")}
    elif mode in ("control", "insert"):
        texts = [r["text"] for r in frozen() if r["cohort"] == mode]
    else:
        assert mode in ("output", "output-control")
        cohort = "insert" if mode == "output" else "control"
        pairs = list(read(WORK / "outputs.jsonl"))
        assert len(pairs) == 256
        texts = [r["text"] for r in pairs if r["cohort"] == cohort and r["arm"] in ("base", "lora")]
    texts = list(dict.fromkeys(texts))
    assert 1 <= len(texts) <= (117 if mode == "complete" else 64)
    cached = _load_cache()
    print("Unique, missing", len(texts), sum(digest(t) not in cached for t in texts), flush=True)
    folder = RESULTS / "sentence-sft-1217"
    folder.mkdir(exist_ok=True, parents=True)
    if "--cached-only" in sys.argv:
        texts = [t for t in texts if digest(t) in cached]
    with (
        (folder / f"pangram-{mode}.jsonl").open("w", encoding="utf-8", newline="\n") as f,
        ThreadPoolExecutor(3) as ex,
    ):
        for i in range(0, len(texts), 3):
            failed = False
            for job in [ex.submit(scan, t) for t in texts[i : i + 3]]:
                try:
                    row = job.result()
                except (RuntimeError, ValueError, OSError) as err:
                    print("Scan stopped", type(err).__name__, str(err).split(":")[0][:18])
                    failed = True
                    continue
                f.write(json.dumps(row) + "\n")
                f.flush()
            if failed:
                raise SystemExit(1)
    print("Completed", mode, len(texts))


if __name__ == "__main__":
    main()
