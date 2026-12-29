"""Colab L4 job: Strict thinking-mode audit + surface-cleanup ablation on 115 Step 2 winners.

Runs from /content/audit with:
  data/audit_pool.jsonl
  smaug_setup.py

Stages:
  1. Minimal surface cleanup of each raw winner (typos, spacing, duplicated sentences, broken grammar ONLY)
  2. Strict thinking-mode audit (Qwen3-8B, enable_thinking=True) of BOTH raw and cleaned texts
  3. Score all unique cleaned texts with Smaug E4B
Outputs under /content/audit/out/.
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

D = pathlib.Path("/content/audit")
O = D / "out"
O.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(D))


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


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


CLEAN_PROMPT = """Proofread the passage below with MINIMAL edits.
Fix ONLY mechanical errors:
- spelling typos
- missing spaces after punctuation
- accidentally duplicated/repeated sentences (delete the duplicate)
- clearly broken grammar (e.g. subject-verb disagreement)

DO NOT rephrase, polish, formalize, or change the author's wording, tone, or sentence structure where it is already grammatical. If there are no mechanical errors, return the passage unchanged.
Output ONLY the proofread passage with no commentary.

{text}"""

STRICT_JUDGE_PROMPT = """You are a strict, skeptical editor auditing a rewrite against its reference passage.
Below are PASSAGE A and PASSAGE B in random order. One is the reference and one is the rewrite.

PASSAGE A:
{a}

PASSAGE B:
{b}

Treat {orig_side} as the REFERENCE and {cand_side} as the REWRITE. Be strict and check every claim carefully:
1. contradiction: Does the REWRITE contradict or shift any claim, timeframe, quantity, opinion, or recommendation from the REFERENCE? (Example: "multiple days" -> "one day" is true.)
2. added: Does the REWRITE invent ANY fact, event, timeframe, or detail not stated in the REFERENCE? (Example: adding "I bought it a few days ago" is true.)
3. dropped: Does the REWRITE omit any meaningful fact, condition, name, number, or point from the REFERENCE?
4. errors: Does the REWRITE misstate any name, number, date, or entity?
5. surface_defects: Does the REWRITE contain ANY spelling typos, missing spaces after punctuation, accidentally duplicated sentences, or awkward/broken grammar?
6. better_prose: Comparing PASSAGE A vs PASSAGE B blindly as a human reader, which reads more cleanly and naturally overall? Return "A", "B", or "tie". (Any passage with typos, missing spaces, duplicated sentences, or broken grammar CANNOT win or tie a clean passage.)

Think carefully step by step, then end with one line in this exact JSON format:
VERDICT: {{"contradiction": false, "added": false, "dropped": false, "errors": false, "surface_defects": false, "better_prose": "tie", "reason": "brief explanation"}}"""


def main():
    from vllm import LLM, SamplingParams

    pool = read_jsonl(D / "data/audit_pool.jsonl")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    model_name = "Qwen/Qwen3-14B" if vram_gb >= 38 else "Qwen/Qwen3-8B"
    log(f"Loaded {len(pool)} winners. GPU={torch.cuda.get_device_name(0)}, model={model_name}")

    llm = LLM(model_name, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=0.88, seed=0)
    tok = llm.get_tokenizer()

    # ---- Stage 1: Minimal surface cleanup
    log("Stage 1: Minimal surface cleanup...")
    clean_chats = [
        tok.apply_chat_template(
            [{"role": "user", "content": CLEAN_PROMPT.format(text=r["raw_text"])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in pool
    ]
    outs = llm.generate(clean_chats, SamplingParams(temperature=0.0, max_tokens=300, seed=0))
    for r, o in zip(pool, outs):
        cleaned = " ".join(o.outputs[0].text.split()).strip()
        if len(cleaned.split()) < 15:
            cleaned = r["raw_text"]
        r["clean_text"] = cleaned
        r["clean_sha256"] = digest(cleaned)
        r["surface_changed"] = (cleaned.strip() != r["raw_text"].strip())
    n_changed = sum(1 for r in pool if r["surface_changed"])
    log(f"Stage 1 done: {n_changed}/{len(pool)} texts modified by minimal surface cleanup.")

    # ---- Stage 2: Strict thinking-mode audit of BOTH raw and cleaned texts
    jobs = []
    seen_jobs = set()
    for r in pool:
        for variant, text, h in (
            ("raw", r["raw_text"], r["sha256"]),
            ("clean", r["clean_text"], r["clean_sha256"]),
        ):
            key = (r["id"], h)
            if key not in seen_jobs:
                seen_jobs.add(key)
                jobs.append((r["id"], h, r["orig_text"], text))

    log(f"Stage 2: Strict thinking-mode judging {len(jobs)} unique (id, text) pairs...")
    rng = random.Random(20261219)
    judge_chats, meta = [], []
    for pid, h, orig, cand in jobs:
        flip = rng.random() < 0.5
        if flip:
            a, b = cand, orig
            orig_side, cand_side = "PASSAGE B", "PASSAGE A"
        else:
            a, b = orig, cand
            orig_side, cand_side = "PASSAGE A", "PASSAGE B"
        p = STRICT_JUDGE_PROMPT.format(a=a, b=b, orig_side=orig_side, cand_side=cand_side)
        judge_chats.append(
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
        meta.append((pid, h, flip))

    t0 = time.time()
    outs = llm.generate(judge_chats, SamplingParams(temperature=0.0, max_tokens=1536, seed=0))
    strict_map = {}
    for (pid, h, flip), o in zip(meta, outs):
        txt = o.outputs[0].text
        tail = txt.split("</think>")[-1]
        m = re.findall(r"VERDICT:\s*(\{.*?\})", tail, re.S)
        v = None
        if m:
            try:
                v = json.loads(m[-1])
            except Exception:
                v = None
        meaning_pass = False
        surface_clean = False
        prose = "unknown"
        reason = ""
        if isinstance(v, dict):
            meaning_pass = (
                v.get("contradiction") is False
                and v.get("added") is False
                and v.get("dropped") is False
                and v.get("errors") is False
            )
            surface_clean = (v.get("surface_defects") is False)
            reason = str(v.get("reason", ""))
            bp = str(v.get("better_prose", "")).strip().upper()
            if bp == "TIE":
                prose = "tie"
            elif bp in ("A", "B"):
                if (bp == "A" and flip) or (bp == "B" and not flip):
                    prose = "better"
                else:
                    prose = "worse"
        strict_map[(pid, h)] = {
            "verdict": v,
            "meaning_pass": meaning_pass,
            "surface_clean": surface_clean,
            "prose": prose,
            "reason": reason,
            "strict_clean_pass": bool(meaning_pass and surface_clean and prose in ("better", "tie")),
        }

    for r in pool:
        r["raw_audit"] = strict_map[(r["id"], r["sha256"])]
        r["clean_audit"] = strict_map[(r["id"], r["clean_sha256"])]

    write_jsonl(O / "audited.jsonl", pool)
    raw_ok = sum(1 for r in pool if r["raw_audit"]["strict_clean_pass"])
    cln_ok = sum(1 for r in pool if r["clean_audit"]["strict_clean_pass"])
    log(f"Stage 2 done in {time.time()-t0:.0f}s: raw strict_clean_pass={raw_ok}/{len(pool)}, clean strict_clean_pass={cln_ok}/{len(pool)}")

    del llm
    free_gpu()

    # ---- Stage 3: Score all unique cleaned texts with Smaug E4B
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

    unique = {r["clean_sha256"]: r["clean_text"] for r in pool}
    hashes = list(unique.keys())
    texts = [scoring.norm_text(unique[h]) for h in hashes]
    log(f"Stage 3: Scoring {len(hashes)} unique cleaned texts with Smaug E4B...")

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

    write_jsonl(O / "smaug_clean.jsonl", smaug_rows)
    log(f"Stage 3 done in {time.time()-t0:.0f}s: scored {len(smaug_rows)} cleaned texts.")
    log("ALL DONE")


if __name__ == "__main__":
    main()
