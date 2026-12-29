"""Run a single frozen 55-passage comparison of the scaled adapter and the pilot."""

import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import sentence_forced as forced
import sentence_reward_eval as pilot
import sentence_reward_view as view
from scale_bundle import OUT as BASE_OUT
from scale_bundle import WORK as ROOT
from scale_screen import WEIGHT_HASH, rows, sha

STRICT = os.environ.get("GADSBY_STRICT") == "1"
FIDELITY = os.environ.get("GADSBY_FIDELITY") == "1"
WORK = ROOT / "strict" if STRICT else ROOT
OUT = BASE_OUT / "strict" if STRICT else BASE_OUT
EXTRA = [ROOT / "eval"] if STRICT else []
if FIDELITY:
    if STRICT:
        raise ValueError("Select one study at a time")
    WORK = ROOT.parent / "sentence-fidelity-1218"
    OUT = BASE_OUT.parent / WORK.name
    EXTRA = [ROOT / "eval", ROOT / "strict/eval"]
EVAL = WORK / "eval"
DEST = OUT / "eval"
FIT = WORK / "fit"


def unpack(expected):
    archive = WORK / "fit.zip"
    assert sha(archive) == expected
    keep = {"run.json", "steps.jsonl", "margins.jsonl"}
    if not FIDELITY:
        keep.add("epoch1.json")
    for folder in ("adapter",) if FIDELITY else ("epoch1", "adapter"):
        keep.update(f"{folder}/{f}" for f in ("adapter_config.json", "adapter_model.safetensors"))
    with ZipFile(archive) as z:
        assert set(z.namelist()) == keep and len(z.namelist()) == len(keep)
        assert z.testzip() is None
        for name in sorted(keep):
            path = FIT / name
            path.parent.mkdir(exist_ok=True, parents=True)
            data = z.read(name)
            if path.exists() and path.read_bytes() != data:
                raise FileExistsError(path)
            path.write_bytes(data)
    check()


def check():
    meta = json.loads((FIT / "run.json").read_bytes())
    pairs = rows(WORK / "pairs.jsonl")
    assert (
        meta["parent_sha256"]
        == WEIGHT_HASH
        == json.loads((pilot.OUT / "run.json").read_bytes())["adapter_sha256"]
    )
    assert meta["pairs_sha256"] == sha(WORK / "pairs.jsonl")
    assert meta["pairs"] == len(pairs)
    assert meta["epochs"] == (1 if FIDELITY else 2) and meta["pairs_per_update"] == 4
    assert meta["steps"] == ((len(pairs) + 3) // 4) * meta["epochs"]
    if FIDELITY:
        selection = json.loads((OUT / "selection.json").read_bytes())
        assert meta["pairs_sha256"] == selection["pairs_sha256"]
        assert len(pairs) <= 64 and meta["lr"] == 3e-6 and meta["beta"] == 0.1
        assert {r["key"] for r in pairs}.isdisjoint(c["key"] for c in forced.cases())
        assert selection["reserved_sha256"] == sha(WORK / "reserved.jsonl")
        assert {r["group_id"] for r in pairs}.isdisjoint(
            x["group_id"] for x in rows(WORK / "reserved.jsonl")
        )
    assert meta["prompt"] == forced.PROMPT and meta["examples"] == list(map(list, forced.EXAMPLES))
    assert meta["adapter_sha256"] != WEIGHT_HASH
    for snap in meta["checkpoints"]:
        assert snap["adapter_sha256"] == sha(FIT / snap["path"] / "adapter_model.safetensors")
    assert meta["adapter_sha256"] == sha(FIT / "adapter" / "adapter_model.safetensors")
    assert not {r["key"] for r in forced.cases()} & {r["key"] for r in rows(ROOT / "pool.jsonl")}
    steps = rows(FIT / "steps.jsonl")
    assert [x["step"] for x in steps] == list(range(1, meta["steps"] + 1))
    for epoch in range(1, meta["epochs"] + 1):
        assert sum(s["pairs"] for s in steps if s["epoch"] == epoch) == len(pairs)
    margins = rows(FIT / "margins.jsonl")
    assert [r["key"] for r in pairs] == [r["key"] for r in margins]
    assert sum(r["dpo_margin"] > 0 for r in margins) == meta["train_positive_margins"]
    print("Verified", len(pairs), meta["steps"], meta["adapter_sha256"])
    return meta


def generate():
    meta = check()
    for name in ("run.json", "steps.jsonl", "margins.jsonl"):
        (OUT / name).write_bytes((FIT / name).read_bytes())
    if not (DEST / "run.json").exists():
        forced.main(EVAL, DEST, FIT / "adapter", meta["adapter_sha256"])
    assert json.loads((DEST / "run.json").read_bytes())["adapter_sha256"] == meta["adapter_sha256"]
    pilot.diff(EVAL, pilot.EVAL, EXTRA)
    kind = "fidelity" if FIDELITY else "strict" if STRICT else "scale"
    pilot.package(meta, WORK, f"gadsby-1.7b-{kind}-dpo.zip", f"{kind} preference study")


def render():
    cases = view.load_cases(Path(pilot.WORK.name) / "eval", WORK.relative_to(ROOT.parent))
    page = (
        view.PAGE.replace(
            "Did preference training improve the edits?",
            "Did training on meaning errors help?"
            if FIDELITY
            else "Did more pairs improve the edits?",
        )
        .replace("The parent editor and its DPO-trained version", "The pilot and the new editor")
        .replace("Parent", "Pilot")
        .replace(" parent ", " pilot ")
        .replace("DPO", "Fidelity DPO" if FIDELITY else "Strict DPO" if STRICT else "Scaled DPO")
    )
    (OUT / "review.html").write_text(view.render(cases, page), encoding="utf8")


def report():
    check()
    pilot.report(EVAL, OUT, pilot.EVAL, pilot.DEST, EXTRA)
    render()


if __name__ == "__main__":
    {"unpack": unpack, "generate": generate, "report": report, "render": render}[sys.argv[1]](
        *sys.argv[2:]
    )
