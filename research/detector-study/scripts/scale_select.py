"""Prepare shuffled editorial packets, then assemble disjoint, independently approved preferences."""

import json
import random
import re
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict

from open_detector_probe import digest
from scale_bundle import SCRIPTS, WORK
from scale_screen import SEED, passage, rows, save
from sentence_forced import check
from smaug_setup import REV

SIZE = 160
MARGIN = 0.10


def num(s):
    return sorted(re.findall(r"\d+(?:[.,]\d+)*%?", s))


def shard(start):
    return WORK / f"shard-{start:05d}"


def prepare(start):
    folder = shard(start)
    folder.mkdir(exist_ok=True)
    selected = rows(WORK / "selected.jsonl")[start : start + SIZE]
    cases = {c["key"]: c for c in selected}
    base = {s["sha256"]: s for s in rows(WORK / "baseline.jsonl")}
    zpath = WORK / f"scored-{start:05d}.zip"
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        replies = [json.loads(line) for line in z.read(zpath.stem + ".jsonl").splitlines()]
    assert len(replies) == len(cases) * 16
    assert {(r["key"], r["draw"]) for r in replies} == {(k, i) for k in cases for i in range(16)}
    candidates = defaultdict(list)
    tasks = []
    print("Raw", len(replies), Counter(x["status"] for x in replies))
    for r in replies:
        if r["status"] != "edit":
            continue
        key = r["key"]
        c = cases[key]
        s = base[key]
        assert s["verdict"] == "AI" and s["marked_flagged"] and s["revision"] == REV
        assert check(r, c) == "edit" and num(c["before"]) == num(r["raw"])
        assert digest(passage(c, r["raw"])["text"]) == r["sha256"]
        gain = 100 * (s["marked_score"] - r["marked_score"])
        candidates[key].append({**r, "gain": gain})
        tasks.append({"id": r["sha256"], "before": c["before"], "after": r["raw"]})
    save(folder / "nli-input.jsonl", tasks)
    nf = folder / "nli.jsonl"
    if not nf.exists():
        subprocess.run(
            [sys.executable, SCRIPTS / "scale_nli.py", folder / "nli-input.jsonl", nf], check=True
        )
    nli = {r["id"]: r for r in rows(nf)}
    assert len(nli) == len(tasks)
    review = []
    links = []
    rng = random.Random(SEED + start)
    stats = Counter()
    for idx, c in enumerate(selected, start):
        vs = candidates[c["key"]]
        for v in vs:
            n = nli[v["sha256"]]
            v["nli"] = min(n["forward"], n["reverse"])
            v["priority"] = v["nli"] + v["overlap"] * 0.22
        # Keep promising alternatives of both kinds. The detector cannot decide acceptability.
        vs = sorted(vs, key=lambda v: (-v["gain"], v["sha256"]))
        if len(vs) < 2 or vs[0]["gain"] < MARGIN or vs[0]["gain"] - vs[-1]["gain"] < MARGIN:
            continue
        stats["competitive"] += 1
        viable = [v for v in vs if v["nli"] >= 0.3 and v["overlap"] >= 0.60]
        if (
            len(viable) < 2
            or viable[0]["gain"] < MARGIN
            or viable[0]["gain"] - viable[-1]["gain"] < MARGIN
        ):
            continue
        stats["shortlisted"] += 1
        # Reserve both high- and low-score options. Break orientation before manual review.
        winners = [
            v for v in viable if v["gain"] >= MARGIN and v["gain"] - viable[-1]["gain"] >= MARGIN
        ]
        alternatives = [v for v in viable if viable[0]["gain"] - v["gain"] >= MARGIN]
        quality = lambda v: v["priority"]
        ordered = (
            sorted(winners, key=quality, reverse=True)[:3]
            + sorted(alternatives, key=quality, reverse=True)[:3]
        )
        ordered += [viable[0], viable[-1]] + sorted(viable, key=quality, reverse=True)
        shortlist = []
        for v in ordered:
            if v not in shortlist:
                shortlist.append(v)
            if len(shortlist) >= 6:
                break
        # Ensure the shortlist really contains at least one qualifying contrast.
        shortlist.sort(key=lambda v: -v["gain"])
        if shortlist[0]["gain"] - shortlist[-1]["gain"] < MARGIN:
            shortlist[-1] = viable[-1]
        rng.shuffle(shortlist)
        review.append(
            {
                "id": str(idx),
                "left": c["left"],
                "before": c["before"],
                "right": c["right"],
                "options": [v["raw"] for v in shortlist],
            }
        )
        links.append({"id": str(idx), "key": c["key"], "options": shortlist})
    print("Packet", stats, sum(len(r["options"]) for r in review))
    save(folder / "options.jsonl", links)
    save(folder / "review.jsonl", review)
    for i in range(0, len(review), 20):
        save(folder / f"read-{i // 20}.jsonl", review[i : i + 20])


def validated(start):
    p = shard(start)
    packet = rows(p / "review.jsonl")
    opts = rows(p / "options.jsonl")
    judges = [json.loads((p / f"gate{i}.json").read_text(encoding="utf-8-sig")) for i in (1, 2)]
    for j in judges:
        assert set(j) == {c["id"] for c in packet}
        assert all(
            len(j[c["id"]]) == len(c["options"]) and set(j[c["id"]]) <= set("PMQB") for c in packet
        )
    for row, info in zip(packet, opts, strict=True):
        assert row["id"] == info["id"] and row["options"] == [v["raw"] for v in info["options"]]
        for i, v in enumerate(info["options"]):
            v["judgments"] = "".join(j[row["id"]][i] for j in judges)
        yield info


def pairs(vs):
    # At most two disjoint pairs per location.
    pool = sorted(
        (v for v in vs if v["judgments"] == "PP"), key=lambda v: (-v["gain"], v["sha256"])
    )
    picked = []
    while len(pool) >= 2 and len(picked) < 2:
        if pool[0]["gain"] < MARGIN or pool[0]["gain"] - pool[-1]["gain"] < MARGIN:
            break
        picked.append((pool.pop(0), pool.pop()))
    return picked


def verify_file(starts, tag):
    data = rows(WORK / "selected.jsonl")
    docs = []
    metadata = []
    counts = Counter()
    for start in starts:
        for row in validated(start):
            c = data[int(row["id"])]
            assert c["key"] == row["key"]
            counts["reviewed"] += 1
            approved = [v for v in row["options"] if v["judgments"] == "PP"]
            counts["approved_candidates"] += len(approved)
            if len(approved) < 2:
                continue
            if not pairs(approved):
                continue
            counts["qualified"] += 1
            counts["pairs"] += len(pairs(approved))
            docs.append(passage(c))
            # All approved options for that prompt are rescored to catch batch ranking changes.
            for v in approved:
                docs.append(passage(c, v["raw"]))
            metadata.append({"index": int(row["id"]), "choices": approved})
    print("Preliminary", counts, flush=True)
    assert len(docs) == len({digest(r["text"]) for r in docs})
    save(WORK / f"{tag}-refs.jsonl", metadata)
    save(WORK / f"{tag}-in.jsonl", docs)


def finalize(tags, limit=320):
    data = rows(WORK / "selected.jsonl")
    sets = [[], []]
    seen = set()
    inputs = set()
    for tag in tags:
        scores = rows(WORK / f"{tag}-scores.jsonl")
        docs = rows(WORK / f"{tag}-in.jsonl")
        by_hash = {}
        for r, d in zip(scores, docs, strict=True):
            assert (
                r["sha256"] == digest(d["text"])
                and r["revision"] == REV
                and not r["truncated"]
                and not r["short"]
            )
            by_hash[r["sha256"]] = r
        for record in rows(WORK / f"{tag}-refs.jsonl"):
            c = data[record["index"]]
            k = c["key"]
            assert k not in inputs
            inputs.add(k)
            baseline = by_hash[k]
            if baseline["verdict"] != "AI" or not baseline["marked_flagged"]:
                continue
            variants = record["choices"]
            for v in variants:
                assert (
                    v["judgments"] == "PP" and digest(passage(c, v["raw"])["text"]) == v["sha256"]
                )
                v["gain"] = 100 * (baseline["marked_score"] - by_hash[v["sha256"]]["marked_score"])
            for rank, (a, b) in enumerate(pairs(variants)):
                for v in (a, b):
                    assert v["sha256"] not in seen
                    seen.add(v["sha256"])
                sets[rank].append(
                    {
                        **c,
                        "chosen": a["raw"],
                        "rejected": b["raw"],
                        "chosen_hash": a["sha256"],
                        "rejected_hash": b["sha256"],
                        "gain_pp": a["gain"],
                        "separation_pp": a["gain"] - b["gain"],
                        "rank": rank + 1,
                        "original_score": baseline["marked_score"],
                        "chosen_score": by_hash[a["sha256"]]["marked_score"],
                        "rejected_score": by_hash[b["sha256"]]["marked_score"],
                    }
                )
    print("Verified", len(sets[0]), "passages", sum(map(len, sets)), "pairs")
    rng = random.Random(SEED + 30)
    for candidates in sets:
        rng.shuffle(candidates)
    retain = (sets[0] + sets[1])[:limit]
    rng.shuffle(retain)
    if limit > 0:
        print("Training", len(retain), Counter(r["source"] for r in retain))
        save(WORK / "pairs.jsonl", retain)
    return sets


if __name__ == "__main__":
    op, *args = sys.argv[1:]
    if op == "prepare":
        for s in args:
            prepare(int(s))
    elif op == "verify":
        verify_file(list(map(int, args[1:])), args[0])
    elif op in ("finalize", "count"):
        finalize(args, 0 if op == "count" else 320)
    else:
        raise ValueError(op)
