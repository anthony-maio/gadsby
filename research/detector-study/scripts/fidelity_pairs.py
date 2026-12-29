"""Create blind fidelity packets using only previously sampled training groups."""

import csv
import json
import random
import sys
from collections import Counter
from statistics import mean

from open_detector_probe import digest
from scale_bundle import OUT as PRIOR_OUT
from scale_bundle import WORK as PRIOR
from scale_screen import passage, rows, save, sha
from scale_select import validated
from sentence_forced import cases, check, words

WORK = PRIOR.parent / "sentence-fidelity-1218"
OUT = PRIOR_OUT.parent / WORK.name
SEED = 181217
PANEL = 46
CAP = 64


def source():
    path = PRIOR / "strict/pairs.jsonl"
    assert sha(path) == "971ca8d0f37f9f7d37dc357ad8dd56eb1e4aa50dcfde4681f9542606a74bc890"
    assert (
        sha(PRIOR / "selected.jsonl")
        == "f7f60447a4e2b33cbed03537e86548eeb0e53a643e41d0a13b5d352bc89a9c00"
    )
    allowed = {c["key"]: c for c in rows(path)}
    controls = {c["group_id"] for c in rows(PRIOR / "reserved.jsonl")}
    assert len(allowed) == len({c["group_id"] for c in allowed.values()}) == 227
    assert all(c["group_id"] not in controls and c["split"] == "train" for c in allowed.values())
    for blocked in (cases(), rows(PRIOR.parent / "sentence-reward-1217/pairs.jsonl")):
        assert set(allowed).isdisjoint(r["key"] for r in blocked)
    selected = rows(PRIOR / "selected.jsonl")
    audit = json.loads((PRIOR_OUT / "hashes.json").read_bytes())
    items = []
    for start in range(0, 1280, 160):
        for name, checksum in audit[str(start)].items():
            if name.endswith(".zip"):
                continue
            assert sha(PRIOR / f"shard-{start:05d}" / name) == checksum
        for r in validated(start):
            k = r["key"]
            if k not in allowed:
                continue
            p = allowed[k]
            c = selected[int(r["id"])]
            assert c.items() <= p.items() and digest(passage(c)["text"]) == k
            [positive] = [v for v in r["options"] if v["sha256"] == p["chosen_hash"]]
            assert positive["raw"] == p["chosen"] and positive["judgments"] == "PP"
            negatives = [v for v in r["options"] if v["judgments"] == "MM"]
            if not negatives:
                continue
            options = [positive, *negatives]
            for v in options:
                assert check(v, c) == "edit" and digest(passage(c, v["raw"])["text"]) == v["sha256"]
            items.append((c, options))
    assert len(items) == 138 and sum(len(o) - 1 for c, o in items) == 233
    rng = random.Random(SEED)
    rng.shuffle(items)
    for _, options in items:
        rng.shuffle(options)
    return items


def build():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    items = source()
    for start in range(0, len(items), PANEL):
        packet = [
            {
                "id": str(i + 1),
                **{k: c[k] for k in ("left", "before", "right")},
                "options": [v["raw"] for v in opts],
            }
            for i, (c, opts) in enumerate(items[start : start + PANEL], start)
        ]
        save(WORK / f"blind-{start // PANEL}.jsonl", packet)
    return items


def finalize():
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_setup import MODEL, REV
    from transformers import AutoTokenizer

    items = build()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    entries = {}
    hashes = {}
    for i in range(3):
        f = WORK / f"votes-{i}.json"
        votes = json.loads(f.read_text(encoding="utf-8-sig"))
        assert set(votes) == {str(j + 1) for j in range(i * PANEL, (i + 1) * PANEL)}
        entries.update(votes)
        hashes[f.name] = sha(f)
    counts = Counter()
    eligible = []
    for n, (c, opts) in enumerate(items, 1):
        vs = entries[str(n)]
        assert len(vs) == len(opts)
        for o, (label, reason) in zip(opts, vs, strict=True):
            assert label in ("P", "M", "U", "Q") and (label != "M" or reason.strip())
            counts[o["judgments"] + label] += 1
            o["label"] = label
            o["reason"] = reason
            o["tokens"] = len(tok.encode(o["raw"], add_special_tokens=False))
        [a] = [o for o in opts if o["judgments"] == "PP"]
        if a["label"] != "P":
            continue
        choices = []
        for b in opts:
            if b["judgments"] != "MM" or b["label"] != "M":
                continue
            wgap = len(words(a["raw"])) - len(words(b["raw"]))
            tgap = a["tokens"] - b["tokens"]
            ogap = a["overlap"] - b["overlap"]
            if abs(wgap) > 4 or abs(tgap) > 5 or abs(ogap) > 0.19:
                continue
            cost = abs(tgap) + abs(wgap) + 8 * abs(ogap)
            choices.append(
                (
                    cost,
                    b["sha256"],
                    {
                        **c,
                        "chosen": a["raw"],
                        "rejected": b["raw"],
                        "chosen_hash": a["sha256"],
                        "rejected_hash": b["sha256"],
                        "positive_votes": "PPPP",
                        "negative_votes": "MMM",
                        "error": b["reason"],
                        "row": n,
                        "word_gap": wgap,
                        "token_gap": tgap,
                        "overlap_gap": ogap,
                        "chosen_overlap": a["overlap"],
                        "rejected_overlap": b["overlap"],
                    },
                )
            )
        if choices:
            eligible.append(min(choices)[2])
    assert len({x["group_id"] for x in eligible}) == len(eligible)
    rng = random.Random(SEED + 1)
    rng.shuffle(eligible)
    n = min(16, len(eligible) // 4)
    reserved = eligible[:n]
    train = eligible[n : n + CAP]
    assert train and reserved
    save(WORK / "reserved.jsonl", reserved)
    save(WORK / "pairs.jsonl", train)
    with (WORK / "training.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols = [
            "id",
            "source",
            "before",
            "chosen",
            "rejected",
            "error",
            "token_gap",
            "word_gap",
            "row",
        ]
        w = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(train)
    info = {
        "seed": SEED,
        "candidates": len(items),
        "judgments": counts,
        "eligible": len(eligible),
        "train": len(train),
        "reserved": n,
        "sources": Counter(c["source"] for c in train),
        "means": {
            key: mean(c[key] for c in train)
            for key in ("word_gap", "token_gap", "chosen_overlap", "rejected_overlap")
        },
        "pairs_sha256": sha(WORK / "pairs.jsonl"),
        "reserved_sha256": sha(WORK / "reserved.jsonl"),
        "reviews": hashes,
    }
    (OUT / "selection.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    {"build": build, "finalize": finalize}[sys.argv[1]]()
