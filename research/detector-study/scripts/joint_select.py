"""Lock pilot choices, score reference edits separately and blind the final review."""

import json
import random
from collections import Counter

from choice_report import join_votes
from choice_select import check, digest, passage, rows, save, scores
from joint_packets import SEED, WORK, blind_id, original

REFS = ("natural", "recast", "voice")
PICKS = ("prose8", "prose16", "minimum")
CONTROL = ("first", "live", "earliest", "best8", "best")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def editorial_screen(xs):
    source = {blind_id(c): c for c in xs}
    grades = {}
    for i in range(3):
        packet = rows(WORK / f"prose-{i}.jsonl")
        votes = read_json(WORK / f"prose-{i}.json")
        assert set(votes) == {r["id"] for r in packet}
        for r in packet:
            c = source[r["id"]]
            assert all(c[k] == r[k] for k in ("before", "left", "right"))
            for text, grade in zip(r["options"], votes[r["id"]], strict=True):
                h = digest(passage(c, text)["text"])
                assert h not in grades and grade in "BTW"
                grades[h] = grade
    return grades


def choose(variants, grades, limit, band):
    eligible = [v for v in variants[:limit] if grades.get(v["hash"]) in ("B", "T")]
    if not eligible:
        return None
    best = min(eligible, key=lambda v: (v["pct"], v["draw"]))
    if not band:
        return best
    near = [v for v in eligible if v["pct"] <= best["pct"] + band]
    return min(near, key=lambda v: (grades[v["hash"]] != "B", v["draw"]))


def lock():
    xs, selections = original()
    grades = editorial_screen(xs)
    assert set(grades) == {
        v["hash"] for s in selections for v in s["variants"] if v["filter"] == "PP"
    }
    print("Prose screen", Counter(grades.values()))
    primary = scores()
    known = join_votes()
    docs = {}
    novel = {}
    locked = []
    path = WORK / "selection.jsonl"
    if path.exists():
        # The first scored versions are authoritative, even if a draft changed later.
        assert digest(path.read_text(encoding="utf8")) == (
            "6dc0c2a881fb1660056effda8221b0b2f0a8f4d0ece1fc00abfa6a1aa188c4cc"
        )
        fixed = rows(path)
        refs = {
            name: {blind_id(c): r["choices"][name]["after"] for c, r in zip(xs, fixed, strict=True)}
            for name in REFS
        }
    else:
        refs = {name: read_json(WORK / f"{name}.json") for name in REFS}
    assert all(set(r) == {blind_id(c) for c in xs} for r in refs.values())
    for c, s in zip(xs, selections, strict=True):
        k = c["key"]
        docs[k] = passage(c)
        targets = {name: s["arms"][name] for name in CONTROL}
        vs = s["variants"]
        assert len(vs) == 16 and vs == sorted(vs, key=lambda v: v["draw"])
        assert all(v["pct"] == primary[v["hash"]]["marked_score"] * 100 for v in vs)
        targets["prose8"] = choose(vs, grades, 8, 0.10)
        targets["prose16"] = choose(vs, grades, 16, 0.10)
        targets["minimum"] = choose(vs, grades, 16, 0)
        statuses = {}
        for name, edits in refs.items():
            text = edits[blind_id(c)].strip()
            statuses[name] = check({"raw": text, "ended": True}, c)
            targets[name] = {"after": text} if statuses[name] == "edit" else None
        choices = {}
        for name, v in targets.items():
            if v is None:
                choices[name] = None
                continue
            text = v["after"]
            doc = passage(c, text)
            h = digest(doc["text"])
            if name not in REFS:
                assert h == v["hash"]
            if name in REFS + PICKS or name == "first":
                docs[h] = doc
            blind = digest("forced-55:" + k + text)[:12]
            if blind not in known:
                record = {
                    "blind": blind,
                    **{p: c[p] for p in ("left", "before", "right")},
                    "after": text,
                }
                assert novel.setdefault(blind, record) == record
            choices[name] = {
                "hash": h,
                "after": text,
                "blind": blind,
                "draw": v.get("draw"),
                "screen": grades.get(h) if name not in REFS else None,
            }
        locked.append({"id": c["id"], "key": k, "choices": choices, "ref_check": statuses})
    packed = list(novel.values())
    random.Random(SEED + 11).shuffle(packed)
    save(WORK / "selection.jsonl", locked)
    save(WORK / "novel.jsonl", packed)
    save(WORK / "documents.jsonl", list(docs.values()))
    print("Reference checks", Counter(t for r in locked for t in r["ref_check"].values()))
    for name in PICKS:
        print(name, sum(bool(r["choices"][name]) for r in locked))


if __name__ == "__main__":
    lock()
