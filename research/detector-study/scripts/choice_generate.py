"""Draw up to 16 distinct rewrites per frozen sentence with the unmerged 17-pair pilot.

Run from /content after sentence_setup.py. Keep every attempt, including copies,
failed checks and duplicate edits, so a 16-draw budget can be evaluated separately.
"""

import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import scale_common as frozen

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE = Path("qwen")
PARENT = Path("parent")
CASES = Path("cases.jsonl")
LOG = Path("attempts.jsonl")
REPORT = Path("generation.json")
WEIGHTS = "b9282a13f3949d79734935e9e7521784e37c9c4121c31042fb5a0f4e25c9f793"
CONFIG = "e9fb0dccf6f275d7214f2b46e3b7b82f017a37e6fe107a9f4bfef36cd1c954bd"
SNAPSHOT = "d182e810bfc0c590c19419b4731013dd3ce5f62250551aacbc08d74d39617ded"
INPUTS = "bd9147dbb5f1d6596e317e1bb5e9ef822f8531b23cf1da7c1737d7555bae1ca9"
SEED = 171255
TARGET = 16
LIMIT = 96
BATCH = 40
FILL = [(1, 0.75), (2, 0.9), (2, 0.75), (1, 0.9)]
SAMPLE = {"top_p": 0.95, "top_k": 50}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    cases = list(frozen.read(CASES))
    if frozen.digest(json.dumps(cases, sort_keys=True)) != INPUTS:
        raise ValueError("Expected the original 55 cases in sentence_forced.cases() order")
    if (
        sha(PARENT / "adapter_model.safetensors") != WEIGHTS
        or sha(PARENT / "adapter_config.json") != CONFIG
    ):
        raise ValueError("Expected the original 17-pair pilot weights and config")
    # SHA-256 of the sorted sha256sum manifest for the pinned sentence_setup snapshot.
    files = {
        p.name: sha(p)
        for p in sorted(BASE.iterdir())
        if p.suffix in {".json", ".safetensors", ".txt", ".jinja"}
    }
    manifest = "".join(f"{value}  {name}\n" for name, value in files.items())
    if frozen.digest(manifest) != SNAPSHOT:
        raise ValueError(f"Unexpected Qwen3-1.7B snapshot: {files}")
    return cases, files


def generate(cases, tok, editor, options, set_seed, log, prefix=()):
    prompts = {
        (c["key"], n): tok.apply_chat_template(
            frozen.messages(c, n), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for c in cases
        for n in (1, 2)
    }
    seen = {c["key"]: set() for c in cases}
    draws = Counter()
    statuses = Counter()
    by_key = {c["key"]: c for c in cases}
    for row in prefix:
        key = row["key"]
        draws[key] += 1
        assert draws[key] == row["draw"] and frozen.check(row, by_key[key]) == row["status"]
        identity = tuple(frozen.words(row["raw"]))
        assert row["unique"] == (row["status"] == "edit" and identity not in seen[key])
        if row["unique"]:
            seen[key].add(identity)
        statuses[row["status"]] += 1
        log.write(json.dumps(row) + "\n")
    if prefix:
        assert all(0 < len(v) <= TARGET for v in seen.values())
        print("Resuming", len(prefix), "draws", sum(map(len, seen.values())), "edits", flush=True)

    def run(batch, prompt, temperature):
        enc = tok(
            [prompts[c["key"], prompt] for c in batch],
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
        ).to("cuda")
        sampling = dict(SAMPLE, temperature=temperature) if temperature else {}
        output = editor.generate(**enc, **options, do_sample=bool(temperature), **sampling)
        replies = output[:, enc["input_ids"].shape[1] :].tolist()
        for c, ids in zip(batch, replies, strict=True):
            key = c["key"]
            draws[key] += 1
            ended = tok.eos_token_id in ids
            if ended:
                ids = ids[: ids.index(tok.eos_token_id)]
            raw = tok.decode(ids, skip_special_tokens=False)
            row = {
                "key": key,
                "draw": draws[key],
                "raw": raw,
                "ended": ended,
                "tokens": len(ids),
                "prompt": prompt,
                "temperature": temperature,
            }
            status = frozen.check(row, c)
            statuses[status] += 1
            identity = tuple(frozen.words(raw))
            unique = status == "edit" and identity not in seen[key]
            if unique:
                seen[key].add(identity)
            row.update(status=status, unique=unique)
            log.write(json.dumps(row) + "\n")
        log.flush()

    # Retain the pilot's seed, ordering and eight-item batches until its first valid edit.
    for n in range(1, 13):
        pending = [c for c in cases if not seen[c["key"]]]
        if not pending:
            break
        set_seed(SEED + n)
        for i in range(0, len(pending), 8):
            run(pending[i : i + 8], min(n, 2), 0.0 if n == 1 else 0.75 if n <= 4 else 0.9)
        print("Pilot round", n, statuses, flush=True)

    # Schedule at most the number of missing edits. Even an all-valid batch cannot
    # run past the 16th distinct edit or the attempt limit for any case.
    wave = 0
    while True:
        prompt, temperature = FILL[wave % len(FILL)]
        pending = []
        for c in cases:
            key = c["key"]
            count = min(4, TARGET - len(seen[key]), LIMIT - draws[key])
            pending.extend([c] * count)
        if not pending:
            break
        pending.sort(key=lambda c: len(prompts[c["key"], prompt]))
        set_seed(SEED + 13 + wave + (1000 if prefix else 0))
        for i in range(0, len(pending), BATCH):
            run(pending[i : i + BATCH], prompt, temperature)
        wave += 1
        print(
            "Fill", wave, draws.total(), "draws", sum(map(len, seen.values())), "edits", flush=True
        )

    counts = {key: len(items) for key, items in seen.items()}
    return {
        "cases": len(cases),
        "attempts": draws.total(),
        "statuses": statuses,
        "unique": sum(counts.values()),
        "complete": all(n == TARGET for n in counts.values()),
        "draws_by_key": draws,
        "unique_by_key": counts,
    }


def main():
    import peft
    import torch
    import transformers

    start = time.monotonic()
    if LOG.exists() or REPORT.exists():
        raise FileExistsError("Preserve the existing attempts and report before rerunning")
    if (transformers.__version__, peft.__version__) != ("5.23.0", "0.21.3"):
        raise ValueError("Run sentence_setup.py for Transformers 5.23.0 and PEFT 0.21.3")
    cases, files = verify()
    config = json.loads((PARENT / "adapter_config.json").read_bytes())
    tok = transformers.AutoTokenizer.from_pretrained(
        BASE, local_files_only=True, padding_side="left"
    )
    source = Path("prefix.jsonl")
    prefix = list(frozen.read(source)) if source.exists() else []
    dtype = torch.float16 if prefix else torch.bfloat16
    base = transformers.AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).cuda()
    editor = peft.PeftModel.from_pretrained(base, str(PARENT), is_trainable=False).eval()
    options = {
        "max_new_tokens": 96,
        "bad_words_ids": [tok.encode(t, add_special_tokens=False) for t in ("KEEP", " KEEP")],
        "num_beams": 1,
        "use_cache": True,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
    }
    print("Loaded pilot", WEIGHTS, torch.cuda.get_device_name(), flush=True)
    with LOG.open("x", encoding="utf8", newline="\n") as log, torch.inference_mode():
        stats = generate(cases, tok, editor, options, transformers.set_seed, log, prefix)
    meta = {
        "model": config["base_model_name_or_path"],
        "revision": config["revision"],
        "base_sha256": files,
        "adapter_sha256": WEIGHTS,
        "adapter_config_sha256": CONFIG,
        "merged": False,
        "cases_sha256": sha(CASES),
        "attempts_sha256": sha(LOG),
        "script_sha256": sha(Path(__file__)),
        "common_sha256": sha(Path(frozen.__file__)),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "device": torch.cuda.get_device_name(),
        "dtype": "bfloat16 then float16" if prefix else "bfloat16",
        "prefix_draws": len(prefix),
        "prefix_sha256": sha(source) if prefix else None,
        "fill_seed_offset": 1000 if prefix else 0,
        "attention": "sdpa",
        "seed": SEED,
        "target": TARGET,
        "max_draws": LIMIT,
        "pilot_batch": 8,
        "pilot_temperatures": [0.0] + [0.75] * 3 + [0.9] * 8,
        "fill_batch": BATCH,
        "fill_prompt_temperature_cycle": FILL,
        "fill_draws_per_wave": 4,
        "options": options,
        "sampling": SAMPLE,
        "seconds": time.monotonic() - start,
        **stats,
    }
    REPORT.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print("DONE generation", stats["attempts"], stats["unique"], stats["complete"], flush=True)


if __name__ == "__main__":
    main()
