"""Select at each site separately, then combine the frozen choices without reranking."""

import json
import random
from collections import Counter, defaultdict

from choice_select import REV, digest, rows, save, sha
from joint_packets import original
from joint_select import editorial_screen
from multi_bundle import OUT, PRIOR, WORK, locations
from multi_prepare import SEED, extras

NAMES = ("original", "one", "two", "three")


def check_scores(name):
    docs = rows(WORK / f"{name}.jsonl")
    file = OUT / f"{name}-scores.jsonl"
    assert f"DONE {len(docs)} {sha(file)}" in (WORK / f"{name}.log").read_text(encoding="utf8")
    by = {}
    for d, v in zip(docs, rows(file), strict=True):
        h = digest(d["text"])
        assert h == v["sha256"] and h not in by and v["revision"] == REV
        assert not v["short"] and not v["truncated"]
        values = [v["marked_score"]] if name == "rank" else v["scores"] + [v["document_score"]]
        assert all(0 <= x <= 1 for x in values)
        by[h] = v
    return by


def grades(cs):
    ids = {digest("screen:" + c["key"])[:10]: c for c in cs}
    result = defaultdict(str)
    for stage in "abp":
        accepted = "PUM" if stage != "p" else "BTW"
        seen = set()
        for j in range(3):
            part = stage + str(j)
            batch = rows(WORK / f"{part}.jsonl")
            labels = json.loads((WORK / f"{part}.json").read_text(encoding="utf-8-sig"))
            assert set(labels) == {d["id"] for d in batch}
            for r in batch:
                rid = r["id"]
                c = ids[rid]
                assert rid not in seen and all(c[k] == r[k] for k in ("before", "left", "right"))
                seen.add(rid)
                assert len(labels[rid]) == 8 and set(labels[rid]) <= set(accepted)
                for val, vote in zip(r["options"], labels[rid], strict=True):
                    h = digest(c["left"] + val + c["right"])
                    result[h] += vote
        assert seen == set(ids)
    assert len(result) == 880 and all(len(label) == 3 for label in result.values())
    return result


def pick(candidates):
    assert len(candidates) == 8
    passed = [v for v in candidates if v["grade"] in ("PPB", "PPT")]
    if passed:
        cutoff = min(v["pct"] for v in passed) + 0.10
        chosen = min(
            [v for v in passed if v["pct"] <= cutoff],
            key=lambda v: (v["grade"][2] != "B", v["draw"]),
        )
    else:

        def quality(v):
            f = v["grade"]
            return (f[:2].count("M"), -f[:2].count("P"), "BTW-".index(f[2]), v["draw"])

        chosen = min(candidates, key=quality)
    return dict(chosen, screened=bool(passed), eligible=len(passed))


def assemble(positions, chosen, n):
    t = positions[0]["left"] + positions[0]["before"] + positions[0]["right"]
    spans = [None] * 3
    chunks = []
    offset = end = 0
    for c in sorted(positions, key=lambda z: len(z["left"])):
        i = c["slot"] - 1
        a = len(c["left"])
        assert a >= end and t == c["left"] + c["before"] + c["right"]
        value = chosen[i]["after"] if i < n else c["before"]
        chunks.extend((t[end:a], value))
        offset += a - end
        spans[i] = [offset, offset + len(value)]
        offset += len(value)
        end = a + len(c["before"])
    doc = "".join(chunks) + t[end:]
    assert all((doc[a:b] != positions[i]["before"]) == (i < n) for i, (a, b) in enumerate(spans))
    return {"text": doc, "intervals": spans}


def select():
    xs, old = original()
    known = editorial_screen(xs)
    prior = rows(PRIOR / "selection.jsonl")
    cs, options = extras()
    flags = grades(cs)
    by = check_scores("rank")
    assert set(flags) == set(by)
    for variants in options.values():
        for v in variants:
            h = v["hash"]
            v.update(grade=flags[h], pct=100 * by[h]["marked_score"])
    assert rows(WORK / "positions.jsonl") == [v for c in xs for v in locations(c)]
    selected = []
    docs = []
    packet = []
    for c, y, z in zip(xs, old, prior, strict=True):
        assert c["id"] == y["id"] == z["id"]
        marks = locations(c)
        candidates = [
            [dict(v, grade=v["filter"] + known.get(v["hash"], "-")) for v in y["variants"][:8]]
        ]
        candidates.extend(options[r["key"]] for r in marks[1:])
        chosen = [pick(vs) for vs in candidates]
        past = z["choices"]["prose8"]
        assert bool(past) == chosen[0]["screened"]
        if past:
            assert chosen[0]["hash"] == past["hash"]
        record = {"id": c["id"], "source": c["source"], "chosen": chosen, "arms": {}}
        original_text = None
        for n, name in enumerate(NAMES):
            doc = assemble(marks, chosen, n)
            h = digest(doc["text"])
            arm = {"hash": h, "count": n, "screened": all(v["screened"] for v in chosen[:n])}
            if not n:
                assert h == c["key"]
                original_text = doc["text"]
            else:
                arm["blind"] = digest("multi-review:" + h)[:12]
                packet.append(
                    {"blind": arm["blind"], "before": original_text, "after": doc["text"]}
                )
            docs.append(doc)
            record["arms"][name] = arm
        selected.append(record)
    assert len({digest(x["text"]) for x in docs}) == len(docs) == 220
    assert len({x["blind"] for x in packet}) == 165
    random.Random(SEED + 14).shuffle(packet)
    save(WORK / "selected.jsonl", selected)
    save(WORK / "final.jsonl", docs)
    save(WORK / "review.jsonl", packet)
    print("Marks passing", [sum(s["chosen"][i]["screened"] for s in selected) for i in range(3)])
    print(
        "Cumulative",
        Counter(sum(arm["screened"] for arm in s["arms"].values()) - 1 for s in selected),
    )


if __name__ == "__main__":
    select()
