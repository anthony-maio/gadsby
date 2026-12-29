"""Run the round 2 editor at 55 fixed locations, requiring actual wording changes."""

import hashlib
import json
import os
import random
import re
from collections import Counter

from open_detector_probe import RESULTS, digest, read
from sentence_outputs import parse
from sentence_r2_data import WORK as PREVIOUS

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

WORK = PREVIOUS.parent / "sentence-forced-1217"
OUT = RESULTS / WORK.name
ADAPTER = PREVIOUS / "gadsby-1.7b-sentence-r2"
EXPECTED = "d1407e15765e51d5525c1a0056802772caf2ebd03f325c8eeb1c5702597545ec"
SEED = 171255
PROMPT = (
    "Rewrite the sentence between <edit> and </edit> in different words. "
    "The editor has selected that sentence for a required rewrite. Use the rest of the paragraph as context. "
    "Make the wording natural and clear. Preserve the writer's voice, point of view, facts, names, numbers, "
    "qualifications, and level of certainty. Do not add claims. "
    "Return only one new sentence. No tags, comments, explanations, or surrounding text."
)
EXAMPLES = [
    (
        "My train was late. <edit>Due to the fact that it was raining, I waited inside.</edit> I could see the platform from there.",
        "I waited inside because it was raining.",
    ),
    (
        "Our team tested the new sensor. <edit>It can take up to five minutes for the reading to appear.</edit> The display then switches off.",
        "The reading can take as long as five minutes to appear.",
    ),
]
RETRY = (
    "Paraphrase the marked sentence. Restructure the wording, even if the original is well written. "
    "Use a different phrasing that says the same thing in the same voice. Keep all facts, names, numbers and "
    "qualifiers intact. The surrounding passage is for context only. Output just the new sentence."
)


def dump(path, rows):
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Refusing to overwrite different results in {path}")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def words(s):
    return re.findall(r"\w+", s.casefold().replace("'", "").replace("\u2019", ""))


def check(reply, c):
    old = c["before"]
    text, status = parse(reply, old, c["left"], c["right"])
    if status != "edit":
        return status
    if words(text) == words(old):
        return "cosmetic"
    if re.search(r"(?i)^(?:keep\b|(?:rewritten|replacement|output|paraphrase)[^:]{0,18}:)", text):
        return "format"
    if "\n" in text or re.search(r"[.?!]\s+(?=[A-Z])", text) or text[-1] not in ".!?":
        return "boundary"
    if len(words(text)) < 3 or text in c["left"] or text in c["right"]:
        return "scope"
    return "edit"


def cases():
    xs = list(read(PREVIOUS / "positions.jsonl"))
    key = [r for r in read(PREVIOUS / "key.jsonl") if r["cohort"] == "generated"]
    assert xs == key and len(xs) == len({c["key"] for c in xs}) == 55
    assert (
        hashlib.sha256((PREVIOUS / "positions.jsonl").read_bytes()).hexdigest()
        == "294d7f6bf2c7f8f5a4eedd97f349a8389855da495880154a441d188f133b1420"
    )
    for c in xs:
        assert digest(c["left"] + c["before"] + c["right"]) == c["key"]
    return xs


def finish(xs, answers, work=WORK, out=OUT):
    assert len(answers) == 55
    blind = []
    outputs = []
    docs = []
    for c in xs:
        k = c["key"]
        reply = answers[k]
        assert check(reply, c) == "edit"
        text = reply["raw"].strip()
        full = c["left"] + text + c["right"]
        a = len(c["left"])
        b = a + len(text)
        assert digest(full[:a] + c["before"] + full[b:]) == k
        code = digest("forced-55:" + k + text)[:12]
        blind.append(
            {"blind": code, **{i: c[i] for i in ("left", "before", "right")}, "after": text}
        )
        outputs.append(
            {
                **c,
                "arm": "forced",
                "after": text,
                "decision": "edit",
                "blind": code,
                "text": full,
                "sha256": digest(full),
                "interval": [a, b],
                "attempt": reply["attempt"],
            }
        )
        docs.extend(
            [
                {
                    "text": c["left"] + c["before"] + c["right"],
                    "interval": [a, a + len(c["before"])],
                },
                {"text": full, "interval": [a, b]},
            ]
        )
    assert len({i["text"] for i in docs}) == 110 and len({i["blind"] for i in blind}) == 55
    rng = random.Random(SEED)
    rng.shuffle(blind)
    rng.shuffle(docs)
    hashes = {
        name: dump(work / (name + ".jsonl"), data)
        for name, data in (("blind", blind), ("outputs", outputs), ("docs", docs))
    }
    dump(
        out / "outcomes.jsonl",
        [{k: v for k, v in r.items() if k not in ("left", "right", "text")} for r in outputs],
    )
    return hashes


def messages(c, n):
    p = c["left"] + "<edit>" + c["before"] + "</edit>" + c["right"]
    msgs = [{"role": "system", "content": PROMPT if n == 1 else RETRY}]
    for ex, answer in EXAMPLES:
        msgs.extend([{"role": "user", "content": ex}, {"role": "assistant", "content": answer}])
    if n > 1:
        p = "Passage:\n" + p + "\n\nRewrite this sentence in different words:\n" + c["before"]
    msgs.append({"role": "user", "content": p})
    return msgs


def main(work=WORK, out=OUT, adapter=ADAPTER, expected=EXPECTED):
    import peft
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    xs = cases()
    assert (
        hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest() == expected
    )
    config = json.loads((adapter / "adapter_config.json").read_bytes())
    model = config["base_model_name_or_path"]
    rev = config["revision"]
    tok = AutoTokenizer.from_pretrained(
        model, revision=rev, local_files_only=True, padding_side="left"
    )
    base = AutoModelForCausalLM.from_pretrained(
        model, revision=rev, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    editor = peft.PeftModel.from_pretrained(base, str(adapter), is_trainable=False).eval()
    answers = {}
    log = out / "attempts.jsonl"
    blocked = [tok.encode(t, add_special_tokens=False) for t in ("KEEP", " KEEP")]
    print("Loaded", model, expected, torch.cuda.get_device_name())
    with log.open("x", encoding="utf8") as file, torch.inference_mode():
        for n in range(1, 13):
            pending = [c for c in xs if c["key"] not in answers]
            if not pending:
                break
            transformers.set_seed(SEED + n)
            statuses = Counter()
            for i in range(0, len(pending), 8):
                batch = pending[i : i + 8]
                prompts = [
                    tok.apply_chat_template(
                        messages(c, n),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for c in batch
                ]
                enc = tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to(
                    "cuda"
                )
                sample = (
                    {}
                    if n == 1
                    else {"temperature": 0.75 if n <= 4 else 0.9, "top_p": 0.95, "top_k": 50}
                )
                generated = editor.generate(
                    **enc,
                    max_new_tokens=96,
                    bad_words_ids=blocked,
                    do_sample=n > 1,
                    num_beams=1,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    **sample,
                )
                for c, t in zip(
                    batch, generated[:, enc["input_ids"].shape[1] :].tolist(), strict=True
                ):
                    ended = tok.eos_token_id in t
                    if ended:
                        t = t[: t.index(tok.eos_token_id)]
                    raw = tok.decode(t, skip_special_tokens=False)
                    record = {
                        "key": c["key"],
                        "attempt": n,
                        "raw": raw,
                        "ended": ended,
                        "tokens": len(t),
                    }
                    status = check(record, c)
                    record["status"] = status
                    file.write(json.dumps(record) + "\n")
                    statuses[status] += 1
                    if status == "edit":
                        answers[c["key"]] = record
                file.flush()
            print(n, statuses, len(answers), "rewrites", flush=True)
    hashes = finish(xs, answers, work, out)
    meta = {
        "model": model,
        "revision": rev,
        "adapter_sha256": expected,
        "seed": SEED,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "device": torch.cuda.get_device_name(),
        "prompt": PROMPT,
        "examples": EXAMPLES,
        "retry_prompt": RETRY,
        "blocked_ids": blocked,
        "hashes": hashes,
        "attempts_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("DONE", hashes)


if __name__ == "__main__":
    main()
