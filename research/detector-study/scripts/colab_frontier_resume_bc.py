"""Resume Stage B (fast structured blind judge) + Stage C (Smaug E4B) from saved candidates.jsonl."""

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

D = pathlib.Path("/content/frontier")
O = D / "out"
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


JUDGE_PROMPT = """You are an impartial editor comparing TWO versions of a short passage: PASSAGE A and PASSAGE B.
One is the original and one is a rewrite, in random order.

PASSAGE A:
{a}

PASSAGE B:
{b}

Evaluate TWO separate questions:
1. Meaning equivalence (treat {orig_side} as the reference and {cand_side} as the rewrite):
   - contradiction: Does the rewrite contradict the reference (including reversed opinion, sentiment, or recommendation)?
   - added: Does the rewrite add any factual claim, event, detail, or opinion not in the reference?
   - dropped: Does the rewrite omit an important point from the reference? Minor flourishes don't count.
   - errors: Does the rewrite misstate a name, number, date, relationship, or what something is?
2. Writing quality (blind comparison of PASSAGE A vs PASSAGE B):
   - better_prose: Which passage reads more naturally and cleanly to a human reader: "A", "B", or "tie"?

Give a 1-sentence note, then end with one line in this exact JSON format:
VERDICT: {{"contradiction": false, "added": false, "dropped": false, "errors": false, "better_prose": "tie"}}"""


def main():
    from vllm import LLM, SamplingParams

    inputs = read_jsonl(D / "data/inputs.jsonl")
    candidates = read_jsonl(O / "candidates.jsonl")
    orig_by_id = {x["id"]: x for x in inputs}

    screened = []
    seen = set()
    for c in candidates:
        if c.get("local_pass"):
            key = (c["id"], c["sha256"])
            if key not in seen:
                seen.add(key)
                screened.append((c["id"], c["sha256"], orig_by_id[c["id"]]["text"], c["text"]))

    log(f"Stage B (fast): judging {len(screened)} unique locally-valid candidates with Qwen3-8B...")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    model_name = "Qwen/Qwen3-14B" if vram_gb >= 38 else "Qwen/Qwen3-8B"
    llm = LLM(model_name, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    tok = llm.get_tokenizer()
    rng = random.Random(20261219)

    chats, meta = [], []
    for pid, h, orig, cand in screened:
        flip = rng.random() < 0.5
        if flip:
            a, b = cand, orig
            orig_side, cand_side = "PASSAGE B", "PASSAGE A"
        else:
            a, b = orig, cand
            orig_side, cand_side = "PASSAGE A", "PASSAGE B"
        prompt = JUDGE_PROMPT.format(a=a, b=b, orig_side=orig_side, cand_side=cand_side)
        chats.append(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        meta.append((pid, h, flip))

    t0 = time.time()
    outs = llm.generate(chats, SamplingParams(temperature=0.0, max_tokens=200, seed=0))
    judged = []
    for (pid, h, flip), o in zip(meta, outs):
        txt = o.outputs[0].text
        m = re.findall(r"VERDICT:\s*(\{.*?\})", txt, re.S)
        v = None
        if m:
            try:
                v = json.loads(m[-1])
            except Exception:
                v = None
        meaning_pass = False
        prose = "unknown"
        if isinstance(v, dict):
            meaning_pass = (
                v.get("contradiction") is False
                and v.get("added") is False
                and v.get("dropped") is False
                and v.get("errors") is False
            )
            bp = str(v.get("better_prose", "")).strip().upper()
            if bp == "TIE":
                prose = "tie"
            elif bp in ("A", "B"):
                if (bp == "A" and flip) or (bp == "B" and not flip):
                    prose = "better"
                else:
                    prose = "worse"
        judged.append(
            {
                "id": pid,
                "sha256": h,
                "verdict": v,
                "meaning_pass": meaning_pass,
                "prose": prose,
                "acceptable": bool(meaning_pass and prose in ("better", "tie")),
            }
        )
    write_jsonl(O / "judged.jsonl", judged)
    n_acc = sum(1 for j in judged if j["acceptable"])
    n_mp = sum(1 for j in judged if j["meaning_pass"])
    log(f"Stage B done in {time.time()-t0:.0f}s: {n_mp}/{len(judged)} meaning_pass, {n_acc}/{len(judged)} acceptable.")

    del llm
    free_gpu()

    # Stage C: Smaug E4B
    log("Stage C: Preparing Smaug E4B...")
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
        unique[digest(x["text"])] = x["text"]
    for c in candidates:
        if c.get("local_pass"):
            unique[c["sha256"]] = c["text"]

    hashes = list(unique.keys())
    texts = [scoring.norm_text(unique[h]) for h in hashes]
    log(f"Stage C: Scoring {len(hashes)} unique texts with Smaug E4B...")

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
    log(f"Stage C done in {time.time()-t0:.0f}s: scored {len(smaug_rows)} texts.")
    log("ALL DONE")


if __name__ == "__main__":
    main()
