"""Freeze candidate packets before joining independent meaning votes and Smaug results."""

import json
import random
import sys
from collections import Counter, defaultdict

from choice_bundle import OUT, PILOT, PILOT_OUT, WORK
from open_detector_probe import digest
from scale_bundle import SCRIPTS, common
from scale_screen import WEIGHT_HASH, passage, rows, save, sha
from sentence_forced import cases, check, words
from smaug_setup import REV

SEED = 181255
PARTS = 3
SCORES = OUT / "smaug.jsonl"


def baseline():
    xs = cases()
    assert rows(WORK / "cases.jsonl") == xs
    old = {r["key"]: r for r in rows(PILOT / "outputs.jsonl")}
    assert len(old) == len(xs) == 55
    for c in xs:
        y = old[c["key"]]
        assert c.items() <= y.items()
        assert y["text"] == passage(c, y["after"])["text"] and digest(y["text"]) == y["sha256"]
    return xs, old


def prepare():
    xs, old = baseline()
    by_key = {c["key"]: c for c in xs}
    attempts = rows(WORK / "attempts.jsonl")
    meta = json.loads((OUT / "generation.json").read_bytes())
    assert meta["adapter_sha256"] == WEIGHT_HASH and not meta["merged"]
    assert meta["attempts_sha256"] == sha(WORK / "attempts.jsonl")
    assert meta["cases_sha256"] == sha(WORK / "cases.jsonl")
    assert meta["script_sha256"] == sha(SCRIPTS / "choice_generate.py")
    assert meta["common_sha256"] == digest(common())
    assert meta["attempts"] == len(attempts)
    seen = defaultdict(set)
    numbers = Counter()
    variants = defaultdict(list)
    for r in attempts:
        k = r["key"]
        c = by_key[k]
        numbers[k] += 1
        assert r["draw"] == numbers[k] and check(r, c) == r["status"]
        text = r["raw"].strip()
        key = tuple(words(text))
        if not r["unique"]:
            assert r["status"] != "edit" or key in seen[k] or len(seen[k]) == 16
            continue
        assert r["status"] == "edit" and key not in seen[k]
        seen[k].add(key)
        variants[k].append(
            {"draw": r["draw"], "after": text, "hash": digest(passage(c, text)["text"])}
        )
    packet = []
    docs = {}
    rng = random.Random(SEED)
    for i, c in enumerate(xs, 1):
        k = c["key"]
        v = variants[k]
        assert 1 <= len(v) <= 16 and 16 <= numbers[k] <= 96
        assert len(v) == meta["unique_by_key"][k] and numbers[k] == meta["draws_by_key"][k]
        assert len(v) == 16 or numbers[k] == 96
        docs[k] = passage(c)
        docs[old[k]["sha256"]] = passage(c, old[k]["after"])
        for item in v:
            docs[item["hash"]] = passage(c, item["after"])
        rng.shuffle(v)
        packet.append(
            {
                "id": str(i),
                **{a: c[a] for a in ("left", "before", "right")},
                "options": [a["after"] for a in v],
            }
        )
    assert all(digest(d["text"]) == h for h, d in docs.items())
    meta = [
        {"key": c["key"], "draws": numbers[c["key"]], "variants": variants[c["key"]]} for c in xs
    ]
    rng.shuffle(packet)
    for p in range(PARTS):
        save(WORK / f"filter-{p}.jsonl", packet[p::PARTS])
    save(WORK / "index.jsonl", meta)
    save(WORK / "documents.jsonl", list(docs.values()))
    print("Distinct per case", Counter(map(len, variants.values())), "attempts", len(attempts))


def scores():
    assert (
        sha(PILOT_OUT / "smaug.jsonl")
        == "8d4ce55ab1927c7401a7912a4f2d0b7b3dcdb763e90f4e1ae9cb3ae49c41253f"
    )
    by = {}
    docs = rows(WORK / "documents.jsonl")
    assert f"DONE {len(docs)} {sha(SCORES)}" in (WORK / "scores.log").read_text(encoding="utf8")
    for s, doc in zip(rows(SCORES), docs, strict=True):
        h = s["sha256"]
        assert h == digest(doc["text"]) and h not in by and s["revision"] == REV
        assert not s["short"] and not s["truncated"] and 0 <= s["marked_score"] <= 1
        by[h] = s
    previous = rows(PILOT_OUT / "smaug.jsonl")
    assert len(previous) == 110 and all(s["sha256"] in by for s in previous)
    repeat = [by[s["sha256"]] for s in previous]
    assert all(
        s["marked_interval"] == t["marked_interval"] for s, t in zip(previous, repeat, strict=True)
    )
    audit = {
        "checked": len(previous),
        "exact": sum(s == t for s, t in zip(previous, repeat, strict=True)),
        "max_abs_pp": max(
            100 * abs(s["marked_score"] - t["marked_score"])
            for s, t in zip(previous, repeat, strict=True)
        ),
        "label_differences": sum(
            s["verdict"] != t["verdict"] for s, t in zip(previous, repeat, strict=True)
        ),
    }
    (OUT / "rescore.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Document hashes verified", len(by), "Rescore", audit)
    return by


def histories():
    saved = {}
    for run in (
        PILOT,
        PILOT.parent.parent / "sentence-forced-1217",
        PILOT.parent.parent / "sentence-scale-1217/eval",
        PILOT.parent.parent / "sentence-scale-1217/strict/eval",
        PILOT.parent.parent / "sentence-fidelity-1218/eval",
    ):
        judges = [
            json.loads((run / f"rater{i}.json").read_text(encoding="utf-8-sig")) for i in (1, 2, 3)
        ]
        for item in rows(run / "blind.jsonl"):
            blind = item["blind"]
            key = digest(item["left"] + item["before"] + item["right"])
            assert blind == digest("forced-55:" + key + item["after"])[:12]
            record = (item, [j[blind] for j in judges])
            if saved.setdefault(blind, record) != record:
                raise ValueError(f"Conflicting prior review for {blind}")
    return saved


def select():
    xs, old = baseline()
    by = scores()
    refs = rows(WORK / "index.jsonl")
    labels = {}
    frozen = {}
    for part in range(PARTS):
        packet = rows(WORK / f"filter-{part}.jsonl")
        judges = []
        for name in ("a", "b"):
            f = WORK / f"filter-{part}-{name}.json"
            judge = json.loads(f.read_text(encoding="utf-8-sig"))
            assert set(judge) == {r["id"] for r in packet}
            judges.append(judge)
            frozen[f.name] = sha(f)
        for r in packet:
            rid = r["id"]
            i = int(rid) - 1
            assert i not in labels
            assert all(r[field] == xs[i][field] for field in ("left", "before", "right"))
            assert r["options"] == [v["after"] for v in refs[i]["variants"]]
            for j in judges:
                assert len(j[rid]) == len(r["options"]) and set(j[rid]) <= set("PMU")
            labels[i] = ["".join(pair) for pair in zip(*(j[rid] for j in judges), strict=True)]
    seen = histories()
    novel = {}
    selections = []
    for i, (c, r) in enumerate(zip(xs, refs, strict=True)):
        k = c["key"]
        assert k == r["key"]
        for v, vote in zip(r["variants"], labels[i], strict=True):
            v["filter"] = vote
            assert digest(passage(c, v["after"])["text"]) == v["hash"]
            v["pct"] = 100 * by[v["hash"]]["marked_score"]
            v["blind"] = digest("forced-55:" + k + v["after"])[:12]
        options = sorted(r["variants"], key=lambda v: v["draw"])
        passed = [v for v in options if v["filter"] == "PP"]

        def pick(pool):
            return min(pool, key=lambda item: (item["pct"], item["draw"]), default=None)

        f = old[k]
        first = {
            "draw": 0,
            "hash": f["sha256"],
            "after": f["after"],
            "blind": f["blind"],
            "pct": 100 * by[f["sha256"]]["marked_score"],
        }
        arms = {
            "first": first,
            "live": options[0],
            "earliest": next(iter(passed), None),
            "best": pick(passed),
            "budget16": pick([v for v in passed if v["draw"] <= 16]),
        }
        for n in (4, 8):
            arms["best" + str(n)] = pick([v for v in options[:n] if v["filter"] == "PP"])
        for v in arms.values():
            if v is None:
                continue
            h = v["blind"]
            doc = {
                "blind": h,
                **{field: c[field] for field in ("left", "before", "right")},
                "after": v["after"],
            }
            if h in seen:
                assert seen[h][0] == doc
            elif novel.setdefault(h, doc) != doc:
                raise ValueError(h)
        selections.append(
            {
                "key": k,
                "id": c["id"],
                "arms": arms,
                "valid": len(options),
                "passed": len(passed),
                "passes_at": {
                    str(n): sum(v["filter"] == "PP" for v in options[:n]) for n in (1, 4, 8, 16)
                },
                "variants": options,
            }
        )
    save(WORK / "selection.jsonl", selections)
    new = list(novel.values())
    random.Random(SEED + 42).shuffle(new)
    save(WORK / "novel.jsonl", new)
    print("Selection", Counter(x["passed"] for x in selections))
    print("Reviews", len(new))
    return selections, frozen


if __name__ == "__main__":
    {"prepare": prepare, "scores": scores, "select": select}[sys.argv[1]]()
