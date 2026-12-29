"""Mine recoverable shards of 16 proposals per passage on a single Colab GPU."""

import gc
import hashlib
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from scale_common import check, messages, words
from scale_screen import SEED, WEIGHT_HASH, passage, rows, save, sha
from transformers import AutoModelForCausalLM, AutoTokenizer

DRAWS = 16
ROOT = Path("mine")
ROOT.mkdir(exist_ok=True)
START = time.monotonic()


def log(*args):
    print(round(time.monotonic() - START, 1), *args, flush=True)


def numbers(t):
    return sorted(re.findall(r"\d+(?:[.,]\d+)*%?", t))


def load_editor():
    with zipfile.ZipFile("parent.zip") as z:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            z.extract(name, "parent")
    assert sha("parent/adapter_model.safetensors") == WEIGHT_HASH
    opts = {"local_files_only": True}
    tok = AutoTokenizer.from_pretrained("./qwen", padding_side="left", **opts)
    model = AutoModelForCausalLM.from_pretrained(
        "./qwen", dtype=torch.bfloat16, attn_implementation="sdpa", **opts
    )
    model = PeftModel.from_pretrained(model, "parent").merge_and_unload().eval().cuda()
    return tok, model


@torch.inference_mode()
def draw(tok, model, cases, seed):
    """Prefill once per document. Repeat its cache once for each independent continuation."""
    torch.manual_seed(seed)
    prompts = [
        tok.apply_chat_template(
            messages(c, 1), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for c in cases
    ]
    enc = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
    mask = enc.attention_mask
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out = model(**enc, position_ids=pos, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    logits = out.logits[:, -1, :].repeat_interleave(DRAWS, dim=0)
    cache.batch_repeat_interleave(DRAWS)
    mask = mask.repeat_interleave(DRAWS, dim=0)
    position = mask.sum(-1, keepdim=True)
    n = len(cases) * DRAWS
    eos = tok.eos_token_id
    ended = torch.zeros(n, dtype=torch.bool, device="cuda")
    temp = torch.tensor(
        ([1.0] + [0.65] * 4 + [0.85] * 6 + [1.0] * 5) * len(cases), device="cuda"
    ).view(-1, 1)
    block = [tok.encode(x, add_special_tokens=False) for x in ("KEEP", " KEEP")]
    banned = [code[0] for code in block if len(code) == 1]
    cap = min(80, max(len(tok.encode(c["before"], add_special_tokens=False)) for c in cases) + 15)
    generated = []
    for step in range(cap):
        if step == 0 and banned:
            logits[:, banned] = -torch.inf
        scores, indices = torch.topk(logits, k=50, dim=-1)
        probs = (scores.float() / temp).softmax(-1)
        probs.masked_fill_(probs.cumsum(-1) - probs > 0.95, 0)
        # Exponential race is categorical sampling on unnormalized positive weights.
        index = (probs / torch.empty_like(probs).exponential_()).argmax(-1, keepdim=True)
        index[::DRAWS] = 0
        ids = indices.gather(1, index).view(-1)
        ids = ids.masked_fill(ended, eos)
        generated.append(ids)
        ended.logical_or_(ids == eos)
        if (step % 4 == 3 and bool(ended.all())) or step == cap - 1:
            break
        mask = torch.cat((mask, mask.new_ones((n, 1))), dim=1)
        out = model(
            input_ids=ids[:, None],
            attention_mask=mask,
            position_ids=position,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        position = position + 1
    replies = []
    records = torch.stack(generated, dim=1).tolist()
    seen = set()
    for j, t in enumerate(records):
        c = cases[j // DRAWS]
        done = eos in t
        tokens = t[: t.index(eos)] if done else t
        text = tok.decode(tokens, skip_special_tokens=False).strip()
        item = {"key": c["key"], "draw": j % DRAWS, "raw": text, "ended": done}
        status = check(item, c)
        ident = (c["key"], tuple(words(text)))
        if status == "edit":
            a = words(c["before"])
            b = words(text)
            overlap = 2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))
            item["overlap"] = overlap
            if numbers(text) != numbers(c["before"]):
                status = "numbers"
            elif not 0.65 * len(a) <= len(b) <= 1.4 * len(a) or overlap < 0.52:
                status = "distance"
            elif ident in seen:
                status = "duplicate"
            else:
                seen.add(ident)
        replies.append({**item, "status": status})
    return replies


def generate(cases, start):
    tok, editor = load_editor()
    size = 8
    skip = 0
    all_rows = []
    while skip < len(cases):
        target = ROOT / f"g{start + skip:05d}.jsonl"
        if target.exists():
            batch = rows(target)
        else:
            try:
                batch = draw(tok, editor, cases[skip : skip + size], SEED + start + skip)
            except torch.cuda.OutOfMemoryError:
                if size <= 1:
                    raise
                size //= 2
                log("Reduced to", size)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            save(target, batch)
        count = len(batch) // DRAWS
        assert count and len(batch) == count * DRAWS
        assert all(
            x["key"] == cases[skip + i // DRAWS]["key"] and x["draw"] == i % DRAWS
            for i, x in enumerate(batch)
        )
        all_rows.extend(batch)
        skip += count
        if skip % 32 == 0 or skip == len(cases) or skip <= 8:
            log(
                "draw",
                start + skip,
                Counter(x["status"] for x in all_rows),
                torch.cuda.max_memory_allocated(),
            )
    return all_rows


def score(cases, replies, start):
    from scale_smaug import BatchSmaug

    by_key = {c["key"]: c for c in cases}
    kept = [r for r in replies if r["status"] == "edit"]
    docs = [passage(by_key[r["key"]], r["raw"]) for r in kept]
    detector = BatchSmaug()
    scored = detector.score(docs, batch_size=24)
    log("audit", detector.validate(docs, n=8, scores=scored))
    for item, doc, s in zip(kept, docs, scored, strict=True):
        assert hashlib.sha256(doc["text"].encode()).hexdigest() == s["sha256"]
        assert not s["short"] and not s["truncated"]
        item.update(sha256=s["sha256"], marked_score=s["marked_score"], verdict=s["verdict"])
    target = ROOT / f"scored-{start:05d}.jsonl"
    save(target, replies)
    with zipfile.ZipFile(target.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(target, target.name)
    log("scored", start, len(kept), sha(target.with_suffix(".zip")))


def main(first, stop, chunk):
    selected = rows("selected.jsonl")
    stop = min(stop, len(selected))
    log("selected", len(selected), "range", first, stop, chunk)
    for start in range(first, stop, chunk):
        cases = selected[start : min(start + chunk, stop)]
        if (ROOT / f"scored-{start:05d}.zip").exists():
            continue
        cases.sort(key=lambda c: len(words(c["before"])))
        records = generate(cases, start)
        gc.collect()
        torch.cuda.empty_cache()
        score(cases, records, start)
        gc.collect()
        torch.cuda.empty_cache()
    log("DONE", stop)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
