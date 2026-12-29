"""Freeze two more ranked locations alongside the historical anchor on each passage."""

import json
import re

from choice_select import baseline, digest, rows, save, sha
from joint_packets import OUT as PREVIOUS
from joint_packets import WORK as PRIOR
from sentence_candidates import SENT

WORK = PRIOR.with_name("sentence-multi-1218")
OUT = PREVIOUS.with_name(WORK.name)
# Use intact sentences after quoted text, headline joins and the Mr. abbreviation.
FIXED = {
    "p0453": ("At first, he thought", "He never replied,"),
    "p0461": ("There he was, balancing", "As he winked,"),
    "p0464": ("He rambled about", "I answered the call"),
    "p0527": ("Known for its classic", "The diner's closing marks"),
    "p0530": ("The initiative has been well-received", "The library invites"),
    "p0533": ("A town hall meeting", "The debate highlights"),
    "p0536": ("Police are investigating", "The community is rallying"),
    "p0539": ("Stations are located", "The program is expected"),
    "p0532": ("Pine Grove County has unveiled", "said Jane Smith,"),
}


def locations(c):
    t = c["left"] + c["before"] + c["right"]
    assert digest(t) == c["key"]
    first = (len(c["left"]), len(c["left"]) + len(c["before"]))
    matches = list(SENT.finditer(t))
    assert matches[c["index"]].span() == first
    if c["id"] in FIXED:
        pairs = []
        for fragment in FIXED[c["id"]]:
            assert t.count(fragment) == 1
            a = t.index(fragment)
            n = next(m for m in matches if m.start() <= a < m.end())
            pairs.append((a, n.end()))
    else:
        options = [
            (
                not 8 <= len(m.group().split()) <= 40,
                i in (0, len(matches) - 1),
                digest(f"{c['key']}:{i}"),
                m.span(),
            )
            for i, m in enumerate(matches)
            if i != c["index"]
            and not re.search(r'["\n\u201c\u201d]|\*\*', m.group())
            and m.group()[-1] in ".!?"
        ]
        pairs = [o[-1] for o in sorted(options)[:2]]
    bounds = [first, *pairs]
    assert len(bounds) == 3
    assert all(b <= a for (_, b), (a, _) in zip(sorted(bounds), sorted(bounds)[1:]))
    return [
        {
            "id": c["id"],
            "slot": slot,
            "source": c["source"],
            "parent": c["key"],
            "key": c["key"] if slot == 1 else digest(f"multi:{c['key']}:{a}:{b}"),
            "left": t[:a],
            "before": t[a:b],
            "right": t[b:],
        }
        for slot, (a, b) in enumerate(bounds, 1)
    ]


def bundle():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    xs, _ = baseline()
    items = [v for c in xs for v in locations(c)]
    assert len({v["key"] for v in items}) == 165
    save(WORK / "positions.jsonl", items)
    save(WORK / "extra.jsonl", [v for v in items if v["slot"] > 1])
    print(
        "Input",
        digest(json.dumps(rows(WORK / "extra.jsonl"), sort_keys=True)),
        sha(WORK / "extra.jsonl"),
    )


if __name__ == "__main__":
    bundle()
