"""Compare the saved DPO adapter with the prior frozen 55-passage mandatory run."""

import csv
import json
import random
import sys
from collections import Counter
from statistics import mean, median
from zipfile import ZIP_DEFLATED, ZipFile

import sentence_forced as parent
import sentence_forced_report as paired
from open_detector_probe import read
from sentence_reward_sample import OUT, WORK

EVAL = WORK / "eval"
DEST = OUT / "eval"
FIT = WORK / "fit"


def generate():
    selection = json.loads((OUT / "selection.json").read_text())
    meta = json.loads((FIT / "run.json").read_text())
    assert meta["parent_sha256"] == parent.EXPECTED
    assert meta["pairs_sha256"] == selection["pairs_sha256"] == paired.sha(WORK / "pairs.jsonl")
    assert meta["adapter_sha256"] != meta["parent_sha256"]
    assert not {r["key"] for r in parent.cases()} & {
        r["key"] for r in read(WORK / "train-cases.jsonl")
    }
    for name in ("run.json", "steps.jsonl", "margins.jsonl"):
        (OUT / name).write_bytes((FIT / name).read_bytes())
    if not (DEST / "run.json").exists():
        parent.main(EVAL, DEST, FIT / "adapter", meta["adapter_sha256"])
    diff()
    package(meta)


def diff(target=EVAL, previous=parent.WORK, extra=()):
    # Blind IDs are hashes of both input and output. Identical pairs reuse their exact votes.
    old = {}
    for run in dict.fromkeys([parent.WORK, previous, *extra]):
        for r in read(run / "blind.jsonl"):
            if old.setdefault(r["blind"], r) != r:
                raise ValueError("Conflicting blind review IDs")
    new = list(read(target / "blind.jsonl"))
    assert len(new) == 55 and all(old[r["blind"]] == r for r in new if r["blind"] in old)
    novel = [r for r in new if r["blind"] not in old]
    print("New to review", len(novel), parent.dump(target / "novel.jsonl", novel))


def package(meta, work=WORK, filename="gadsby-1.7b-smaug-dpo.zip", title="preference pilot"):
    archive = work / filename
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            z.write(work / "fit" / "adapter" / name, name)
        z.writestr(
            "prompt.json",
            json.dumps({"system": parent.PROMPT, "examples": parent.EXAMPLES}, indent=2),
        )
        z.writestr(
            "README.md",
            f"""# Gadsby 1.7B {title}

Use only for noncommercial research. The parent was trained with a derived subset
of EditLens, CC BY-NC-SA 4.0, https://huggingface.co/datasets/pangram/editlens_iclr.

Load this single adapter over {meta["model"]} at {meta["revision"]}.
The earlier updates are already included. Use PEFT {meta["peft"]} and Transformers {meta["transformers"]}.
Use prompt.json for the system message and two user/assistant demonstrations.
In the last user message wrap one sentence of the full passage in <edit> and </edit>.
Use the Qwen chat template with enable_thinking=False and add_generation_prompt=True.
Start with greedy decoding, 96 new tokens, and block KEEP.
See sentence_forced.py for the exact formatting, validation and retry policy.

The model may change meaning or write awkward prose. Review every suggestion.
The weights are experimental. Check the held-out evaluation before drawing conclusions.
SHA-256 {meta["adapter_sha256"]}
""",
        )
    with ZipFile(archive) as z:
        assert z.testzip() is None
    print(archive, paired.sha(archive))


def report(target=EVAL, out=OUT, previous=parent.WORK, baseline=parent.OUT, extra=()):
    dest = out / "eval"
    diff(target, previous, extra)
    new = {r["blind"] for r in read(target / "novel.jsonl")}
    ids = {r["blind"] for r in read(target / "blind.jsonl")}
    for i in range(1, 4):
        prev = {}
        for run in dict.fromkeys([parent.WORK, previous, *extra]):
            saved = json.loads((run / f"rater{i}.json").read_text(encoding="utf-8-sig"))
            for k, vote in saved.items():
                if prev.setdefault(k, vote) != vote:
                    raise ValueError(f"Conflicting prior ratings for {k}")
        fresh = json.loads((target / f"new{i}.json").read_text(encoding="utf-8-sig")) if new else {}
        assert set(fresh) == new and not set(fresh) & set(prev)
        votes = {k: prev[k] for k in ids - new}
        votes.update(fresh)
        (target / f"rater{i}.json").write_text(json.dumps(votes, indent=2) + "\n")
    paired.main(target, dest)
    old_scores = {
        r["sha256"]: r
        for run in dict.fromkeys([parent.OUT, baseline])
        for r in read(run / "smaug.jsonl")
    }
    for r in read(dest / "smaug.jsonl"):
        if r["sha256"] in old_scores:
            assert old_scores[r["sha256"]] == r

    def table(path):
        with (path / "comparison.csv").open(encoding="utf-8-sig") as f:
            return {r["id"]: r for r in csv.DictReader(f)}

    a, b = table(baseline), table(dest)
    assert a.keys() == b.keys()
    rows = []
    for i in a:
        x, y = a[i], b[i]
        assert x["before_hash"] == y["before_hash"]
        row = {"id": i, "before": x["before"], "original_pct": x["before_pct"]}
        for side, r in [("parent", x), ("trained", y)]:
            row[side] = r["after"]
            for field in (
                "attempt",
                "meaning",
                "preference",
                "after_pct",
                "after_label",
                "after_segments",
            ):
                row[side + "_" + field] = r[field]
        row["different"] = x["after_hash"] != y["after_hash"]
        row["change_pp"] = float(y["after_pct"]) - float(x["after_pct"])
        for side in ("parent", "trained"):
            row[side + "_gain_pp"] = float(row["original_pct"]) - float(row[side + "_after_pct"])
            row[side + "_joint"] = (
                row[side + "_meaning"] == "pass" and row[side + "_gain_pp"] >= 0.1
            )
        rows.append(row)
    with (out / "paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    def summarize(items):
        delta = [r["change_pp"] for r in items]
        if not delta:
            return {"n": 0}
        rng = random.Random(121755)
        boot = sorted(sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(10000))
        return {
            "n": len(items),
            "joint_vs_original": {
                s: sum(r[s + "_joint"] for r in items) for s in ("parent", "trained")
            },
            "joint_without_worse_prose": {
                s: sum(r[s + "_joint"] and r[s + "_preference"] != "worse" for r in items)
                for s in ("parent", "trained")
            },
            "different": sum(r["different"] for r in items),
            "parent_mean_pct": mean(float(r["parent_after_pct"]) for r in items),
            "trained_mean_pct": mean(float(r["trained_after_pct"]) for r in items),
            "change_pp": mean(delta),
            "median_pp": median(delta),
            "paired_bootstrap_95_pp": [boot[249], boot[9749]],
            "lower_by_0.1": sum(d <= -0.1 for d in delta),
            "higher_by_0.1": sum(d >= 0.1 for d in delta),
            "transitions": dict(
                Counter(r["parent_meaning"] + " to " + r["trained_meaning"] for r in items)
            ),
        }

    summary = {
        "all": summarize(rows),
        "both_faithful": summarize(
            [r for r in rows if r["parent_meaning"] == r["trained_meaning"] == "pass"]
        ),
        "both_greedy": summarize(
            [r for r in rows if r["parent_attempt"] == r["trained_attempt"] == "1"]
        ),
        "changed": summarize([r for r in rows if r["different"]]),
    }
    (out / "paired.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    {"generate": generate, "report": report}[sys.argv[1]]()
