"""Draw eight continuations from the pinned round 2 adapter for each training prompt."""

import hashlib
import json
import re
from collections import Counter

from open_detector_probe import RESULTS, digest, read
from sentence_candidates import SENT
from sentence_forced import ADAPTER, EXPECTED, PREVIOUS, check, dump, messages, words

WORK = PREVIOUS.parent / "sentence-reward-1217"
OUT = RESULTS / WORK.name
SEED = 170812
COUNT = 160
DRAWS = 8


def grams(text):
    tokens = re.findall(r"\w+", text.casefold())
    return {tuple(tokens[i : i + 8]) for i in range(len(tokens) - 7)}


def inputs():
    all_rows = list(read(RESULTS / "step2/inputs.jsonl"))
    held = [r for r in all_rows if r["split"] != "train"]
    held_prompts = {tuple(words(r["prompt"])) for r in held}
    held_hashes = {digest(r["text"]) for r in held}
    held_grams = set().union(*(grams(r["text"]) for r in held))
    assert {r["key"] for r in read(PREVIOUS / "positions.jsonl")} <= held_hashes
    pool = []
    seen = set()
    for row in sorted(all_rows, key=lambda r: digest(r["text"])):
        if row["split"] != "train" or row["arm"] != "step2_train":
            continue
        text = row["text"]
        key = digest(text)
        if not 80 <= len(text.split()) <= 120 or key in seen:
            continue
        if (
            tuple(words(row["prompt"])) in held_prompts
            or key in held_hashes
            or grams(text) & held_grams
        ):
            continue
        if re.search(
            r"(^Title:|\[|\]|^I.am sorry|^I.m sorry|^I am sorry|^As an AI|^Here.s|^Sure[,!]|^\*|^#|^Certainly|\n\n|[\u4e00-\u9fff])",
            text,
            re.IGNORECASE,
        ):
            continue
        options = [
            (digest(f"{key}:{i}"), i, m)
            for i, m in list(enumerate(SENT.finditer(text)))[1:-1]
            if 8 <= len(m.group().split()) <= 40
            and not re.search(r'["\n\u201c\u201d]|\*\*', m.group())
        ]
        if not options:
            continue
        _, i, m = min(options)
        a, b = m.span()
        pool.append(
            {
                "key": key,
                "id": row["id"],
                "source": row["source"],
                "generator": row["generator"],
                "left": text[:a],
                "before": text[a:b],
                "right": text[b:],
                "index": i,
            }
        )
        seen.add(key)
    print("Available", len(pool), "taking", COUNT)
    assert len(pool) >= COUNT
    return pool[:COUNT]


def write_inputs():
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    cases = inputs()
    print(Counter(c["source"] for c in cases))
    print("Input hash", dump(WORK / "train-cases.jsonl", cases))
    return cases


def generate():
    import peft
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cases = write_inputs()
    assert (
        hashlib.sha256((ADAPTER / "adapter_model.safetensors").read_bytes()).hexdigest() == EXPECTED
    )
    cfg = json.loads((ADAPTER / "adapter_config.json").read_bytes())
    model = cfg["base_model_name_or_path"]
    rev = cfg["revision"]
    tok = AutoTokenizer.from_pretrained(
        model, revision=rev, local_files_only=True, padding_side="left"
    )
    base = AutoModelForCausalLM.from_pretrained(
        model, revision=rev, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    editor = peft.PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=False).eval()
    blocked = [tok.encode(t, add_special_tokens=False) for t in ("KEEP", " KEEP")]
    print("Loaded", model, EXPECTED, torch.cuda.get_device_name())
    cases.sort(key=lambda c: len(c["before"].split()))
    with torch.inference_mode():
        for i in range(0, len(cases), 4):
            file = WORK / f"batch-{i // 4:02d}.jsonl"
            if file.exists() and len(list(read(file))) == DRAWS * 4:
                continue
            batch = cases[i : i + 4]
            prompts = [
                tok.apply_chat_template(
                    messages(c, 1),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for c in batch
            ]
            enc = tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to(
                "cuda"
            )
            transformers.set_seed(SEED + i)
            replies = []
            for n in (1, DRAWS - 1):
                opts = {} if n == 1 else {"temperature": 0.9, "top_p": 0.95, "top_k": 50}
                out = editor.generate(
                    **enc,
                    num_return_sequences=n,
                    max_new_tokens=96,
                    bad_words_ids=blocked,
                    do_sample=n > 1,
                    num_beams=1,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    **opts,
                )
                for j, t in enumerate(out[:, enc["input_ids"].shape[1] :].tolist()):
                    c = batch[j // n]
                    ended = tok.eos_token_id in t
                    if ended:
                        t = t[: t.index(tok.eos_token_id)]
                    rep = {
                        "key": c["key"],
                        "draw": 0 if n == 1 else j % n + 1,
                        "raw": tok.decode(t, skip_special_tokens=False),
                        "ended": ended,
                    }
                    rep["status"] = check(rep, c)
                    replies.append(rep)
            dump(file, replies)
            print(i + 4, Counter(r["status"] for r in replies), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    generate()
