"""Measure DPO log odds on unused source groups. No sampling or fitting."""

import json
import math
import sys
import zipfile
from statistics import mean, median

from scale_bundle import common
from scale_eval import FIT, OUT, ROOT, WORK, check, pilot
from scale_screen import WEIGHT_HASH, rows, save, sha
from scale_select import finalize


def reserve(tags):
    trained = {r["group_id"] for r in rows(WORK / "pairs.jsonl")}
    unused = [r for r in finalize(tags, 0)[0] if r["group_id"] not in trained]
    assert len(unused) == len({r["group_id"] for r in unused})
    save(WORK / "reserved.jsonl", unused)


def run():
    import peft
    import torch
    import transformers

    meta = check()
    examples = rows(WORK / "reserved.jsonl")
    if not examples:
        print("No unused prompts")
        return
    assert {r["group_id"] for r in examples}.isdisjoint(
        r["group_id"] for r in rows(WORK / "pairs.jsonl")
    )
    assert sha(pilot.FIT / "adapter" / "adapter_model.safetensors") == WEIGHT_HASH
    # Import the same prompt code bundled with the Colab worker.
    with zipfile.ZipFile(ROOT / "mining.zip") as z:
        assert z.read("scale_common.py").decode() == common()
    sys.path.append(str(ROOT / "mining.zip"))
    import scale_fit as train

    tok = transformers.AutoTokenizer.from_pretrained(
        meta["model"], revision=meta["revision"], local_files_only=True
    )
    base = transformers.AutoModelForCausalLM.from_pretrained(
        meta["model"],
        revision=meta["revision"],
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).cuda()
    editor = peft.PeftModel.from_pretrained(base, str(pilot.FIT / "adapter"), is_trainable=False)
    editor.config.use_cache = False
    editor.load_adapter(str(FIT / "adapter"), adapter_name="scaled", is_trainable=False)
    groups = train.batches(
        [train.encode(tok, x) for x in examples], tok.eos_token_id, editor.device
    )
    logits = []
    for name in ("default", "scaled"):
        editor.set_adapter(name)
        scores = train.score(editor, groups)
        logits.append((scores[:, 0] - scores[:, 1]).cpu().tolist())
    delta = [b - a for a, b in zip(*logits, strict=True)]
    n = len(delta)
    wins = sum(d > 0 for d in delta)
    # Wilson interval for the proportion of strict improvements, ties count as misses.
    z = 1.96
    center = (wins + z * z / 2) / (n + z * z)
    half = z * math.sqrt(wins * (1 - wins / n) + z * z / 4) / (n + z * z)
    summary = {
        "prompts": n,
        "reserved_sha256": sha(WORK / "reserved.jsonl"),
        "positive": wins,
        "zero": delta.count(0),
        "fraction": wins / n,
        "wilson_95": [center - half, center + half],
        "median_change_log_odds": median(delta),
        "mean_change_log_odds": mean(delta),
        "pilot_chosen_more_likely": sum(v > 0 for v in logits[0]),
        "final_chosen_more_likely": sum(v > 0 for v in logits[1]),
        "device": torch.cuda.get_device_name(),
    }
    print(summary)
    (OUT / "reserved.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    save(
        OUT / "reserved-margins.jsonl",
        [
            {"key": r["key"], "pilot": a, "scaled": b, "change": b - a}
            for r, a, b in zip(examples, *logits, strict=True)
        ],
    )


if __name__ == "__main__":
    if sys.argv[1] == "reserve":
        reserve(sys.argv[2:])
    elif sys.argv[1] == "run":
        run()
    else:
        raise ValueError(sys.argv[1])
