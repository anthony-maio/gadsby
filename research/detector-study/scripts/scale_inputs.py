"""Build a deterministic, noncommercial pool from fresh EditLens train groups."""

import hashlib
import json
import re
from collections import Counter
from statistics import median

import pyarrow.parquet as pq
from open_detector_probe import RESULTS, STUDY, VALIDATION, digest, read
from sentence_candidates import SENT

ROOT = STUDY.parents[1]
WORK = ROOT / "runs/sentence-scale-1217"
UPSTREAM = ROOT / "data/research/editlens_iclr/data/train-00000-of-00001.parquet"
PIN = "e30b511d27c1f6e95e44e7c316dacff9265996974f32f3d5d073f23b4d7f3c9a"
REVISION = "34ac1ade5a814c4cea098ef70328d92880d1f1c0"
REFUSAL = re.compile(
    r"\bas an? (?:ai|language model)|\b(?:i cannot|i can['\u2019]t|i am unable to) "
    r"(?:generate|create|write|assist|help|provide|comply)|"
    r"^(?:sure[,!]|certainly[,!]|here['\u2019]s (?:an?|the) |title:)",
    re.IGNORECASE,
)
SKIP = re.compile(
    r"[@<>*#\[\]\u201c\u201d\x22\x00-\x1f]|https?://|www\.|\.{2,}|\u2026|"
    r"(?:\d[ .()+-]*){7,}|\b\d{1,5}\s+(?:\w+\s+){1,4}"
    r"(?:street|road|avenue|boulevard|drive|lane|blvd|ave|rd|st)\b|"
    r"[\u3040-\u30ff\u4e00-\u9fff\U0001f000-\U0001ffff]",
    re.IGNORECASE,
)
ABBR = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Mx|Dr|Prof|St|Sr|Jr|Rev|Gen|Gov|Sen|Rep|Lt|Sgt|Capt|"
    r"Corp|Inc|Ltd|Co|No|Dept|Vol|etc|vs|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
    re.IGNORECASE,
)
ENGLISH = re.compile(r"\b(?:the|and|was|an|of|in|is|it|they|a|he|his|i|to|you)\b", re.IGNORECASE)


def grams(text):
    tokens = re.findall(r"\w+", text.casefold())
    return {tuple(tokens[i : i + 8]) for i in range(len(tokens) - 7)}


def protected():
    # Keep the entire previous Step 2 pool out, including all 55 marked examples.
    rows = list(read(RESULTS / "step2/inputs.jsonl"))
    blocked = {digest(r["text"]) for r in rows}
    assert {r["key"] for r in read(ROOT / "runs/sentence-r2-1217/positions.jsonl")} <= blocked
    return set().union(*(grams(r["text"]) for r in rows))


def windows(text):
    """Offsets are zero-based Python string indices, with an exclusive end."""
    for para in re.finditer(r"[^\r\n]+", text):
        matches = list(SENT.finditer(para.group()))
        sizes = [len(m.group().split()) for m in matches]
        for start in range(len(matches) - 2):
            if start and ABBR.search(matches[start - 1].group()):
                continue
            length = 0
            for end in range(start, len(matches)):
                length += sizes[end]
                if length > 120:
                    break
                if length < 80 or end < start + 2:
                    continue
                a = para.start() + matches[start].start()
                b = para.start() + matches[end].end()
                t = text[a:b]
                if not t[0].isupper() or t[-1] not in ".!?" or SKIP.search(t):
                    continue
                if len(ENGLISH.findall(t)) < 4 or t.count("(") != t.count(")"):
                    continue
                if any(ABBR.search(m.group()) for m in matches[start : end + 1]):
                    continue
                for i in range(start + 1, end):
                    target = matches[i].group()
                    if not 8 <= sizes[i] <= 40 or not target[0].isupper():
                        continue
                    if not matches[i + 1].group()[0].isupper() or target.count("(") != target.count(
                        ")"
                    ):
                        continue
                    u, v = para.start() + matches[i].start(), para.start() + matches[i].end()
                    yield (not 12 <= sizes[i] <= 24, abs(length - 95), a, i - start, b, u, v)


def build():
    with UPSTREAM.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == PIN
    manifest = json.loads(VALIDATION.with_name("manifest.json").read_bytes())
    assert manifest["revision"] == REVISION
    fresh = {
        c["group_id"]
        for c in manifest["components"]
        if c["split"] == "train" and not c["frozen"] and not c["selected"]
    }
    assert fresh.isdisjoint(r["group_id"] for r in read(VALIDATION))
    roles = {
        r["group_id"]
        for r in read(ROOT / "runs/editor-v03/source-bindings/role-bindings.jsonl")
        if r["split"] == "train"
        and r["purpose"] == "train_candidates_not_admitted"
        and not r["selected"]
        and not r["frozen"]
    }
    assert fresh == roles
    length_only = {
        r["text_id"] for r in manifest["rejections"] if r["reason"].startswith("text word count ")
    }
    bindings = {
        r["text_id"]: r
        for r in manifest["rows"]
        if r["group_id"] in fresh
        and r["split"] == "train"
        and (
            r["status"] == "unselected"
            or (r["status"] == "rejected" and r["text_id"] in length_only)
        )
    }
    table = pq.read_table(
        UPSTREAM,
        filters=[("split", "=", "train"), ("text_type", "=", "ai_generated")],
        columns=["text_id", "source", "text", "model"],
    )
    held = protected()
    seen = set()
    groups = set()
    pool = []
    for r in sorted(table.to_pylist(), key=lambda r: r["text_id"]):
        link = bindings.get(r["text_id"])
        if not link or link["group_id"] in groups:
            continue
        text = r["text"]
        assert digest(text) == link["text_sha256"] and r["source"] == link["source"]
        if REFUSAL.search(text) or len(text.split()) < 80:
            continue
        for _, _, a, index, b, u, v in sorted(windows(text)):
            excerpt = text[a:b]
            features = grams(excerpt)
            if features & held or features & seen:
                continue
            row = {
                "id": "editlens-" + r["text_id"],
                "key": digest(excerpt),
                "source": r["source"],
                "generator": r["model"],
                "group_id": link["group_id"],
                "left": text[a:u],
                "before": text[u:v],
                "right": text[v:b],
                "index": index,
                "text_id": r["text_id"],
                "doc_sha256": link["text_sha256"],
                "doc_interval": [a, b],
                "target_doc_interval": [u, v],
                "split": "train",
                "text_type": "ai_generated",
                "revision": REVISION,
                "license": "CC-BY-NC-SA-4.0",
                "original_length_filtered": link["status"] == "rejected",
            }
            assert row["left"] + row["before"] + row["right"] == excerpt
            assert list(SENT.finditer(excerpt))[index].span() == (u - a, v - a)
            groups.add(row["group_id"])
            pool.append(row)
            seen.update(features)
            break
    assert len(pool) == len(groups) == len({r["key"] for r in pool})
    assert not held & seen
    return sorted(pool, key=lambda r: digest("scale-1217:" + r["key"]))


if __name__ == "__main__":
    rows = build()
    print(
        "Rows", len(rows), Counter(r["source"] for r in rows), Counter(r["generator"] for r in rows)
    )
    print("Targets in preferred range", sum(12 <= len(r["before"].split()) <= 24 for r in rows))
    print(
        "Median length", median(len((r["left"] + r["before"] + r["right"]).split()) for r in rows)
    )
    print("Source length filtered", sum(r["original_length_filtered"] for r in rows))
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path = WORK / "pool.jsonl"
    WORK.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert data == path.read_bytes()
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print(path, hashlib.sha256(data).hexdigest())
