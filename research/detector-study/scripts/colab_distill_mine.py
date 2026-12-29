"""Colab L4 job: Mine clean, proofread teacher rewrites for distillation (400 fresh passages).

Stages:
  1. Generate 6 few-shot rewrites per passage with Qwen/Qwen3-8B-Base (2,400 candidates)
  2. Filter with local_checks + edit distance [0.15, 0.65], then:
     2a. Minimal surface proofreading (Qwen/Qwen3-8B)
     2b. Difference-first meaning & cleanliness check (Qwen/Qwen3-8B, non-thinking, ~99% parse)
  3. Score all 400 originals + proofread candidates with Smaug E4B
Outputs under /content/distill_mine/out/.
"""

import gc
import hashlib
import importlib
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time
from itertools import groupby

import numpy as np
import torch

D = pathlib.Path("/content/distill_mine")
O = D / "out"
O.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(D))

import local_checks


def log(msg: str):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with (O / "progress.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_jsonl(p: pathlib.Path):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(p: pathlib.Path, rows):
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_edit_distance_ratio(a: str, b: str) -> float:
    wa, wb = a.split(), b.split()
    if not wa:
        return 0.0
    prev = list(range(len(wb) + 1))
    for i, x in enumerate(wa, 1):
        curr = [i] + [0] * len(wb)
        for j, y in enumerate(wb, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if x == y else 1))
        prev = curr
    return prev[-1] / len(wa)


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_base_para(raw: str) -> str:
    t = raw.strip().split("\nPolished:")[0].split("\n\nPolished")[0]
    return " ".join(t.split()).strip()


CLEAN_PROMPT = """Proofread the passage below with MINIMAL edits.
Fix ONLY mechanical errors:
- spelling typos
- missing spaces after punctuation
- accidentally duplicated/repeated sentences (delete the duplicate)
- clearly broken grammar (e.g. subject-verb disagreement)

DO NOT rephrase, polish, formalize, or change the author's wording, tone, or sentence structure where it is already grammatical. If there are no mechanical errors, return the passage unchanged.
Output ONLY the proofread passage with no commentary.

{text}"""

DIFF_JUDGE_PROMPT = """Compare the REWRITE against the REFERENCE strictly.

REFERENCE:
{orig}

REWRITE:
{cand}

First, write ONE line starting with "DIFFS:" listing any factual omissions, invented details, contradictions, name/number errors, or typos/grammar bugs (or "none" if none).
Then end with ONE line in this exact JSON format:
VERDICT: {{"contradiction": false, "added": false, "dropped": false, "errors": false, "surface_defects": false, "natural_prose": true}}"""


def main():
    from vllm import LLM, SamplingParams

    inputs = read_jsonl(D / "data/train_inputs.jsonl")
    fewshot = read_jsonl(D / "data/fewshot.jsonl")
    log(f"Loaded {len(inputs)} train inputs, {len(fewshot)} fewshot examples.")

    # ---- Stage 1: Base few-shot generation
    log("Stage 1: Generating 6 few-shot rewrites/passage with Qwen3-8B-Base...")
    llm = LLM("Qwen/Qwen3-8B-Base", dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    prompts = []
    for x in inputs:
        ex = [f for f in fewshot if f["source"] == x["source"]]
        p = "Below, polished text is rewritten back into the way a person originally wrote it.\n\n"
        p += "".join(f"Polished: {f['polished']}\nOriginal: {f['original']}\n\n" for f in ex)
        prompts.append(p + f"Polished: {x['text']}\nOriginal:")

    t0 = time.time()
    outs = llm.generate(
        prompts,
        SamplingParams(n=6, temperature=0.88, top_p=0.95, max_tokens=230, seed=10, stop=["\nPolished:", "\n\nPolished", "\n\n\n"]),
    )
    del llm
    free_gpu()

    valid = []
    seen = set()
    for x, o in zip(inputs, outs):
        orig = x["text"]
        for k, c in enumerate(o.outputs):
            raw = clean_base_para(c.text)
            if len(raw.split()) < 25 or raw.strip() == orig.strip():
                continue
            fails = local_checks.check(orig, raw)
            if fails:
                continue
            wed = word_edit_distance_ratio(orig, raw)
            if not (0.15 <= wed <= 0.65):
                continue
            h = digest(raw)
            if (x["id"], h) in seen:
                continue
            seen.add((x["id"], h))
            valid.append(
                {
                    "id": x["id"],
                    "source": x["source"],
                    "k": k,
                    "orig_text": orig,
                    "raw_text": raw,
                    "raw_sha256": h,
                    "raw_wed": round(wed, 4),
                }
            )
    log(f"Stage 1 done in {time.time()-t0:.0f}s: {len(valid)} locally-valid in-band candidates.")

    # ---- Stage 2: Proofread + Difference-first strict judge (Qwen3-8B)
    log("Stage 2: Loading Qwen3-8B for proofreading + difference-first audit...")
    llm = LLM("Qwen/Qwen3-8B", dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    tok = llm.get_tokenizer()

    # 2a. Proofread
    t0 = time.time()
    clean_chats = [
        tok.apply_chat_template(
            [{"role": "user", "content": CLEAN_PROMPT.format(text=r["raw_text"])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in valid
    ]
    outs = llm.generate(clean_chats, SamplingParams(temperature=0.0, max_tokens=260, seed=0))
    proofread = []
    seen_clean = set()
    for r, o in zip(valid, outs):
        cleaned = " ".join(o.outputs[0].text.split()).strip()
        if len(cleaned.split()) < 25 or local_checks.check(r["orig_text"], cleaned):
            cleaned = r["raw_text"]
        ch = digest(cleaned)
        if (r["id"], ch) in seen_clean:
            continue
        seen_clean.add((r["id"], ch))
        r["clean_text"] = cleaned
        r["clean_sha256"] = ch
        r["clean_wed"] = round(word_edit_distance_ratio(r["orig_text"], cleaned), 4)
        proofread.append(r)
    log(f"Stage 2a proofreading done in {time.time()-t0:.0f}s: {len(proofread)} unique proofread candidates.")

    # 2b. Difference-first strict judge
    t0 = time.time()
    judge_chats = [
        tok.apply_chat_template(
            [{"role": "user", "content": DIFF_JUDGE_PROMPT.format(orig=r["orig_text"], cand=r["clean_text"])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in proofread
    ]
    outs = llm.generate(judge_chats, SamplingParams(temperature=0.0, max_tokens=220, seed=0))
    n_pass = 0
    for r, o in zip(proofread, outs):
        txt = o.outputs[0].text
        m = re.findall(r"VERDICT:\s*(\{.*?\})", txt, re.S)
        v = None
        if m:
            try:
                v = json.loads(m[-1])
            except Exception:
                v = None
        ok = False
        if isinstance(v, dict):
            ok = (
                v.get("contradiction") is False
                and v.get("added") is False
                and v.get("dropped") is False
                and v.get("errors") is False
                and v.get("surface_defects") is False
                and v.get("natural_prose") is True
            )
        r["judge_verdict"] = v
        r["judge_pass"] = ok
        r["judge_raw"] = txt[:300]
        if ok:
            n_pass += 1
    write_jsonl(O / "mined.jsonl", proofread)
    log(f"Stage 2b judge done in {time.time()-t0:.0f}s: {n_pass}/{len(proofread)} passed strict diff-first judge.")

    del llm
    free_gpu()

    # ---- Stage 3: Smaug E4B scoring
    log("Stage 3: Preparing Smaug E4B...")
    subprocess.run([sys.executable, str(D / "smaug_setup.py")], cwd=str(D), check=True)
    os.chdir(str(D))

    from transformers import AutoModel, AutoTokenizer
    from smaug_setup import REV, verify

    verify()
    opts = {"local_files_only": True, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained("./smaug", **opts)
    model = AutoModel.from_pretrained("./smaug", dtype=torch.bfloat16, **opts).cuda().eval()
    module = type(model).__module__
    scoring = importlib.import_module(module.rsplit(".", 1)[0] + ".scoring")

    unique = {}
    for x in inputs:
        unique[x["sha256"]] = x["text"]
    for r in proofread:
        unique[r["clean_sha256"]] = r["clean_text"]

    hashes = list(unique.keys())
    texts = [scoring.norm_text(unique[h]) for h in hashes]
    log(f"Stage 3: Scoring {len(hashes)} unique texts with Smaug E4B...")

    f_lin = torch.linspace(0, 1, model.config.num_share_buckets, device=model.device)
    proj = torch.stack(
        [
            (1 - 2 * f_lin).clamp_min(0),
            (1 - 2 * (f_lin - 0.5).abs()).clamp_min(0),
            (2 * f_lin - 1).clamp_min(0),
        ],
        dim=1,
    )

    t0 = time.time()
    encoded = tokenizer(texts, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = [e[1:] for e in encoded["offset_mapping"]]
    cfg = model.config
    preps = [None] * len(hashes)

    with torch.inference_mode():
        for size, group in groupby(sorted(range(len(hashes)), key=lambda i: len(ids[i])), key=lambda i: len(ids[i])):
            if size > cfg.window_tokens:
                for j in group:
                    tok_p, pri, offsets[j] = model._token_probs(texts[j], tokenizer, 2)
                    data = {"probs": tok_p, "segp": np.broadcast_to(pri, tok_p.shape), "offsets": offsets[j]}
                    preps[j] = scoring.prepare(data, texts[j])
                continue
            indices = list(group)
            width = min(16, max(1, 8192 // (2 * size - 1)))
            pos = 0
            while pos < len(indices):
                chunk = indices[pos : pos + width]
                x_t = torch.tensor([ids[j] for j in chunk], dtype=torch.long, device=model.device)
                seq = torch.cat([x_t, x_t[:, 1:]], dim=1)
                heads = model(input_ids=seq, attention_mask=torch.ones_like(seq))
                tok_probs = torch.softmax(heads.token_logits[:, x_t.shape[1] :].float(), -1).cpu().numpy()
                shares = torch.softmax(heads.window_logits.float(), -1)
                p = torch.cat([row @ proj for row in shares.split(1)])
                priors = (p / p.sum(dim=1, keepdim=True)).cpu().numpy()
                for j, tp, pr in zip(chunk, tok_probs, priors):
                    data = {"probs": tp, "segp": np.broadcast_to(pr, tp.shape), "offsets": offsets[j]}
                    preps[j] = scoring.prepare(data, texts[j])
                pos += len(chunk)

    order = sorted(range(len(hashes)), key=lambda i: len(offsets[i]))
    smaug_rows = [None] * len(hashes)
    for i in range(0, len(order), 256):
        js = order[i : i + 256]
        decs = scoring.decode_prepared([preps[j] for j in js], cfg.scoring_params, with_marginals=True)
        for j, dec in zip(js, decs):
            marg = dec["marginals"].astype(np.float64)
            doc_pct = float(marg[:, 1:].sum(1).mean()) * 100.0
            verdict_map = {"human": "Human", "mixed": "Mixed", "ai": "AI"}
            smaug_rows[j] = {
                "sha256": hashes[j],
                "label": verdict_map.get(dec["verdict"], dec["verdict"]),
                "document_pct": round(doc_pct, 4),
                "revision": REV,
            }

    write_jsonl(O / "smaug.jsonl", smaug_rows)
    log(f"Stage 3 done in {time.time()-t0:.0f}s: scored {len(smaug_rows)} texts.")
    log("ALL DONE")


if __name__ == "__main__":
    main()
