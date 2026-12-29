"""Blind the writing screen and prepare a separate one-sentence reference test."""

import random
from hashlib import sha256

from choice_select import OUT as PRIOR
from choice_select import WORK as INPUT
from choice_select import baseline, digest, rows, save, sha

WORK = INPUT.with_name("sentence-joint-1218")
OUT = PRIOR.with_name(WORK.name)
SEED = 18122026


def original():
    xs, _ = baseline()
    assert (
        sha(INPUT / "selection.jsonl")
        == "a6c8e097bddd2e5411f61f7a20bdbf5d1d873b7f54d2f1b3d74b70a79937fd06"
    )
    selections = rows(INPUT / "selection.jsonl")
    assert [x["key"] for x in xs] == [s["key"] for s in selections]
    for c, s in zip(xs, selections, strict=True):
        for v in s["variants"]:
            assert v["hash"] == digest(c["left"] + v["after"] + c["right"])
    return xs, selections


def blind_id(c):
    return sha256(("joint:" + c["key"]).encode()).hexdigest()[:9]


def prepare():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    xs, selections = original()
    rng = random.Random(SEED)
    packets, sources = [], []
    for c, s in zip(xs, selections, strict=True):
        text = {"id": blind_id(c), **{k: c[k] for k in ("left", "before", "right")}}
        sources.append(text)
        vs = [v["after"] for v in s["variants"] if v["filter"] == "PP"]
        if vs:
            rng.shuffle(vs)
            packets.append({**text, "options": vs})
    rng.shuffle(sources)
    save(WORK / "sources.jsonl", sources)
    assert len(packets) == 54 and sum(len(r["options"]) for r in packets) == 460
    rng.shuffle(packets)
    packets.sort(key=lambda r: len(r["options"]), reverse=True)
    for part in range(3):
        group = packets[part::3]
        rng.shuffle(group)
        save(WORK / f"prose-{part}.jsonl", group)


if __name__ == "__main__":
    prepare()
