"""Screen full train passages, prioritize informative originals, preserve a random reserve."""

import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
SEED = 171925
WEIGHT_HASH = "b9282a13f3949d79734935e9e7521784e37c9c4121c31042fb5a0f4e25c9f793"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return [json.loads(t) for t in Path(p).read_text(encoding="utf-8").splitlines()]


def save(p, items):
    p = Path(p)
    data = "".join(json.dumps(r, allow_nan=False) + "\n" for r in items).encode()
    if p.exists() and p.read_bytes() != data:
        raise FileExistsError(p)
    alt = p.with_name(p.name + ".tmp")
    alt.write_bytes(data)
    alt.replace(p)
    print(p, len(items), sha(p), flush=True)


def passage(c, text=None):
    if text is None:
        text = c["before"]
    a = len(c["left"])
    return {"text": c["left"] + text + c["right"], "interval": [a, a + len(text)]}


def screen():
    import torch
    from scale_smaug import BatchSmaug

    print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory)
    data = rows("pool.jsonl")
    print("Pool", len(data), sha("pool.jsonl"))
    docs = [passage(c) for c in data]
    model = BatchSmaug()
    scored = model.score(docs, batch_size=24)
    print("Validate", model.validate(docs, n=24, scores=scored))
    assert all(c["key"] == s["sha256"] for c, s in zip(data, scored, strict=True))
    save("baseline.jsonl", scored)
    select()


def select():
    data = rows("pool.jsonl")
    scored = rows("baseline.jsonl")
    groups = defaultdict(list)
    for c, s in zip(data, scored, strict=True):
        assert c["key"] == s["sha256"]
        if s["short"] or s["truncated"] or s["verdict"] != "AI" or not s["marked_flagged"]:
            continue
        delta = abs(s["marked_score"] - 0.9864087485)
        band = 0 if delta > 0.0005 else 1
        groups[band, c["source"]].append(c)
    rng = random.Random(SEED)
    selected = []
    print("Strata", [(key, len(vals)) for key, vals in groups.items()])
    for vals in groups.values():
        rng.shuffle(vals)
    for band in (0, 1):
        options = [v for (k, _), v in groups.items() if k == band]
        level = []
        while any(options):
            rng.shuffle(options)
            for vals in options:
                if vals:
                    level.append(vals.pop())
        selected.extend(level)
    print(Counter(s["verdict"] for s in scored))
    save("selected.jsonl", selected)


if __name__ == "__main__":
    {"screen": screen, "select": select}[sys.argv[1]]()
