"""Rebuild eligible pilot rewrites and all distinct ways of combining the three marks."""

import json
from itertools import product
from zipfile import ZIP_DEFLATED, ZipFile

from choice_select import digest, rows, save, sha
from joint_packets import original
from joint_select import editorial_screen
from multi_bundle import OUT as PREVIOUS
from multi_bundle import WORK as PRIOR
from multi_bundle import locations
from multi_prepare import extras
from multi_select import grades

WORK = PRIOR.with_name("sentence-adaptive-1218")
OUT = PREVIOUS.with_name(WORK.name)
FIXED = ("original", "one", "two", "three")


def compose(data, picks):
    c = data["original"]
    spans = [None] * 3
    chunks = []
    cursor = 0
    size = 0
    for j, (a, b) in sorted(enumerate(c["intervals"]), key=lambda w: w[1][0]):
        assert cursor <= a < b
        prefix = c["text"][cursor:a]
        old = c["text"][a:b]
        after = data["options"][j][picks[j] - 1]["after"] if picks[j] else old
        assert (after != old) == bool(picks[j])
        size += len(prefix)
        spans[j] = [size, size + len(after)]
        size += len(after)
        chunks.extend([prefix, after])
        cursor = b
    chunks.append(c["text"][cursor:])
    return {"text": "".join(chunks), "intervals": spans}


def prepare():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    xs, old = original()
    known = editorial_screen(xs)
    cs, vs = extras()
    screen = grades(cs)
    fixed = rows(PRIOR / "final.jsonl")
    assert (
        sha(PRIOR / "final.jsonl")
        == "f5eadc76f02eb905bccb4025243d6e76564483bd82ac8bf6bd7281f27531a491"
    )
    assert (
        sha(PREVIOUS / "cases.jsonl")
        == "9ab3e7b62aed754a071ec116c66a71a27c7d704a50689e27a1babd6758fa3c8d"
    )
    docs = {digest(d["text"]): d for d in fixed}
    assert len(docs) == 220
    pool = []
    for i, (c, y) in enumerate(zip(xs, old, strict=True)):
        marks = locations(c)
        assert c["key"] == y["key"] == digest(fixed[4 * i]["text"])
        full = [[dict(v, grade=v["filter"] + known.get(v["hash"], "-")) for v in y["variants"][:8]]]
        full.extend([[dict(v, grade=screen[v["hash"]]) for v in vs[m["key"]]] for m in marks[1:]])
        assert all(len(opts) == len({v["hash"] for v in opts}) == 8 for opts in full)
        groups = [
            [
                {f: v[f] for f in ("hash", "after", "draw", "grade")}
                for v in opts
                if v["grade"] in ("PPB", "PPT")
            ]
            for opts in full
        ]
        data = {"id": c["id"], "source": c["source"], "original": fixed[4 * i], "options": groups}
        for k, opts in enumerate(groups):
            for j, v in enumerate(opts, 1):
                pick = [0, 0, 0]
                pick[k] = j
                assert digest(compose(data, pick)["text"]) == v["hash"]
        pool.append(data)
    assert [sum(len(c["options"][i]) for c in pool) for i in range(3)] == [132, 155, 137]
    seen = set()
    cuts = [len(docs)]
    for stage in (1, 2, 3):
        for c in pool:
            for p in product(*(range(len(v) + 1) for v in c["options"][:stage])):
                if not p[-1]:
                    continue
                doc = compose(c, p + (0,) * (3 - stage))
                h = digest(doc["text"])
                assert h not in seen and docs.setdefault(h, doc) == doc
                seen.add(h)
        cuts.append(len(docs))
    assert len(seen) + len(pool) == 2406
    save(WORK / "pool.jsonl", pool)
    save(WORK / "docs.jsonl", list(docs.values()))
    (WORK / "cuts.json").write_text(json.dumps(cuts))
    print("Document boundaries", cuts)
    with ZipFile(WORK / "docs.zip", "w", compression=ZIP_DEFLATED) as z:
        z.write(WORK / "docs.jsonl", "docs.jsonl")


if __name__ == "__main__":
    prepare()
