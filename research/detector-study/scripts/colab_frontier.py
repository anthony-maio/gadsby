"""Colab A100 job: Edit-budget vs. detector-flip frontier on 60 fresh passages.

Runs from /content/frontier with:
  data/inputs.jsonl
  data/fewshot.jsonl
  local_checks.py
  smaug_setup.py

Stages:
  A. Generate 8 candidates per passage across 7 arms:
     - sent1_inst, sent3_inst, half_inst, full_inst (Qwen/Qwen3-14B instruct)
     - sent1_base, half_base, full_base (Qwen/Qwen3-14B-Base few-shot)
  B. Local checks + blind meaning & A/B prose judge (Qwen/Qwen3-14B thinking)
  C. Score all originals + locally-valid candidates with Smaug E4B
Outputs under /content/frontier/out/.
"""

import gc
import hashlib
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time

import numpy as np
import torch

D = pathlib.Path("/content/frontier")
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
    # Levenshtein distance on words
    prev = list(range(len(wb) + 1))
    for i, x in enumerate(wa, 1):
        curr = [i] + [0] * len(wb)
        for j, y in enumerate(wb, 1):
            cost = 0 if x == y else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1] / len(wa)


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def patch_sentences(orig_text: str, sents: list, idx_to_repl: dict) -> str:
    """Replace sentence spans at specified indices in orig_text."""
    out = orig_text
    for idx in sorted(idx_to_repl.keys(), reverse=True):
        s = sents[idx]
        repl = " ".join(idx_to_repl[idx].split()).strip()
        out = out[: s["start"]] + repl + out[s["end"] :]
    return " ".join(out.split())


def mark_passage(orig_text: str, sents: list, indices: list) -> str:
    out = orig_text
    for rank, idx in reversed(list(enumerate(sorted(indices), 1))):
        s = sents[idx]
        tag = f"edit{rank}" if len(indices) > 1 else "edit"
        out = out[: s["start"]] + f"<{tag}>{s['text']}</{tag}>" + out[s["end"] :]
    return out


def parse_json_map(raw: str, n: int):
    raw = raw.strip()
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for k in range(1, n + 1):
        v = obj.get(str(k))
        if not isinstance(v, str) or len(v.strip().split()) < 3:
            return None
        out[k] = " ".join(v.split()).strip()
    return out


# Few-shot sentence-in-context examples for base model (plain human rewrites)
SENT_FEWSHOT = """Below, the bracketed sentence in a polished passage is rewritten in the plain, natural way an ordinary person would write it, keeping the exact same meaning and fitting smoothly with the surrounding sentences.

Passage: All facilities, including the course, presented a high standard of cleanliness. [Upon our visit on a Thursday afternoon, staffing appeared limited, with only one employee observed on duty.] Despite a significant increase in patronage, service was understandably impacted by the single staff member.
Rewrite: We stopped in on a Thursday afternoon and only one girl was working.

Passage: One of the challenges biomechatronic engineers face is creating artificial limbs that behave like natural ones. [To address this, the biomechatronics lab at MIT has developed a prosthetic foot designed to closely mimic the movement and behavior of a standard foot as it walks over different types of terrain.] This artificial foot features a rotating ankle joint connected to an artificial shin.
Rewrite: The biomechatronics lab at MIT has developed a foot that attempts to mimic the normal behavior of a standard foot while walking over various terrain.

Passage: Sean Michael Mullender, 22, from Connah's Quay, was charged on Wednesday following baby Daniel's death in October 2014. [At Mold Crown Court on Thursday, Mr. Justice Wyn Williams granted Mr. Mullender bail, conditional upon his residence at an address in Northumbria.] Mr. Mullender's trial is scheduled for next April.
Rewrite: At Mold Crown Court on Thursday, Mr Justice Wyn Williams bailed him on the condition he stays at an address in Northumbria.

"""


def make_sent_base_prompt(orig_text: str, sents: list, idx: int) -> str:
    s = sents[idx]
    bracketed = orig_text[: s["start"]] + "[" + s["text"] + "]" + orig_text[s["end"] :]
    return SENT_FEWSHOT + f"Passage: {bracketed}\nRewrite:"


def clean_base_line(raw: str) -> str:
    t = raw.strip().split("\n")[0].strip()
    t = re.sub(r"^(?:Rewrite|Original)\s*:\s*", "", t, flags=re.I)
    return " ".join(t.split()).strip()


def clean_base_para(raw: str) -> str:
    t = raw.strip().split("\nPolished:")[0].split("\n\nPolished")[0]
    return " ".join(t.split()).strip()


def select_models():
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb >= 38:
        return "Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base"
    return "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base"


def run_stage_a(inputs, fewshot):
    from vllm import LLM, SamplingParams

    INSTRUCT, BASE = select_models()
    log(f"Selected models for GPU ({torch.cuda.get_device_name(0)}): {INSTRUCT} / {BASE}")
    N_SAMPLES = 8
    candidates = []

    # ---- A1: Instruct arms (sent1_inst, sent3_inst, half_inst, full_inst)
    log("Stage A1: Loading Qwen3-14B (instruct)...")
    llm = LLM(INSTRUCT, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    tok = llm.get_tokenizer()

    def chat(prompt: str) -> str:
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    # 1. sent1_inst
    prompts = []
    for x in inputs:
        marked = mark_passage(x["text"], x["sentences"], x["budgets"]["sent1"])
        p = (
            "Rewrite ONLY the sentence inside <edit>...</edit> so it reads like plain, "
            "natural human writing while keeping the exact same meaning, facts, names, and numbers, "
            "and fitting smoothly with the surrounding sentences. Output ONLY the rewritten sentence, "
            "with no tags or commentary.\n\n"
            f"{marked}"
        )
        prompts.append(chat(p))
    outs = llm.generate(prompts, SamplingParams(n=N_SAMPLES, temperature=0.85, top_p=0.95, max_tokens=140, seed=1))
    for x, o in zip(inputs, outs):
        idx = x["budgets"]["sent1"][0]
        for k, c in enumerate(o.outputs):
            repl = " ".join(c.text.replace("<edit>", "").replace("</edit>", "").split()).strip()
            if len(repl.split()) < 3:
                continue
            full_t = patch_sentences(x["text"], x["sentences"], {idx: repl})
            candidates.append({"id": x["id"], "arm": "sent1_inst", "k": k, "text": full_t, "source": x["source"]})
    log(f"  sent1_inst done: {sum(1 for c in candidates if c['arm']=='sent1_inst')}")

    # 2. sent3_inst & 3. half_inst
    for arm_name, budget_key in (("sent3_inst", "sent3"), ("half_inst", "half")):
        prompts = []
        for x in inputs:
            idxs = x["budgets"][budget_key]
            marked = mark_passage(x["text"], x["sentences"], idxs)
            keys_ex = ", ".join(f'"{i}": "..."' for i in range(1, len(idxs) + 1))
            p = (
                f"Rewrite ONLY the {len(idxs)} marked sentences (<edit1>...</edit1> through "
                f"<edit{len(idxs)}>...</edit{len(idxs)}>) so they read like plain, natural human "
                "writing while keeping the exact same meaning, facts, names, and numbers, and "
                "fitting smoothly with the unchanged sentences. Return ONLY a valid JSON object "
                f"mapping each number to its rewritten sentence, like {{{keys_ex}}}.\n\n"
                f"{marked}"
            )
            prompts.append(chat(p))
        outs = llm.generate(prompts, SamplingParams(n=N_SAMPLES, temperature=0.85, top_p=0.95, max_tokens=360, seed=2))
        for x, o in zip(inputs, outs):
            idxs = x["budgets"][budget_key]
            for k, c in enumerate(o.outputs):
                parsed = parse_json_map(c.text, len(idxs))
                if not parsed:
                    continue
                idx_map = {idxs[rank - 1]: repl for rank, repl in parsed.items()}
                full_t = patch_sentences(x["text"], x["sentences"], idx_map)
                candidates.append({"id": x["id"], "arm": arm_name, "k": k, "text": full_t, "source": x["source"]})
        log(f"  {arm_name} done: {sum(1 for c in candidates if c['arm']==arm_name)}")

    # 4. full_inst
    prompts = []
    for x in inputs:
        p = (
            "Rewrite the passage below so it reads like plain, natural, unpolished human writing "
            "instead of formal AI prose. Keep every fact, name, number, opinion, and key detail intact. "
            "Output ONLY the rewritten passage.\n\n"
            f"{x['text']}"
        )
        prompts.append(chat(p))
    outs = llm.generate(prompts, SamplingParams(n=N_SAMPLES, temperature=0.85, top_p=0.95, max_tokens=260, seed=3))
    for x, o in zip(inputs, outs):
        for k, c in enumerate(o.outputs):
            full_t = " ".join(c.text.split()).strip()
            if len(full_t.split()) < 20:
                continue
            candidates.append({"id": x["id"], "arm": "full_inst", "k": k, "text": full_t, "source": x["source"]})
    log(f"  full_inst done: {sum(1 for c in candidates if c['arm']=='full_inst')}")

    del llm
    free_gpu()

    # ---- A2: Base model arms (sent1_base, half_base, full_base)
    log("Stage A2: Loading Qwen3-14B-Base...")
    llm = LLM(BASE, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)

    # 5. sent1_base & 6. half_base (rewrite each target sentence in context, then splice)
    sent_jobs = []
    for x in inputs:
        needed = sorted(set(x["budgets"]["sent1"]) | set(x["budgets"]["half"]))
        for idx in needed:
            sent_jobs.append((x["id"], idx, make_sent_base_prompt(x["text"], x["sentences"], idx)))
    outs = llm.generate(
        [p for _, _, p in sent_jobs],
        SamplingParams(n=N_SAMPLES, temperature=0.85, top_p=0.95, max_tokens=110, seed=4, stop=["\nPassage:", "\n\n"]),
    )
    sent_rewrites = {}
    for (pid, idx, _), o in zip(sent_jobs, outs):
        sent_rewrites[(pid, idx)] = [clean_base_line(c.text) for c in o.outputs]

    for x in inputs:
        # sent1_base
        idx1 = x["budgets"]["sent1"][0]
        for k, repl in enumerate(sent_rewrites[(x["id"], idx1)]):
            if len(repl.split()) < 3:
                continue
            full_t = patch_sentences(x["text"], x["sentences"], {idx1: repl})
            candidates.append({"id": x["id"], "arm": "sent1_base", "k": k, "text": full_t, "source": x["source"]})
        # half_base
        h_idxs = x["budgets"]["half"]
        for k in range(N_SAMPLES):
            idx_map = {}
            ok = True
            for idx in h_idxs:
                repl = sent_rewrites[(x["id"], idx)][k]
                if len(repl.split()) < 3:
                    ok = False
                    break
                idx_map[idx] = repl
            if ok:
                full_t = patch_sentences(x["text"], x["sentences"], idx_map)
                candidates.append({"id": x["id"], "arm": "half_base", "k": k, "text": full_t, "source": x["source"]})
    log(f"  sent1_base done: {sum(1 for c in candidates if c['arm']=='sent1_base')}")
    log(f"  half_base done: {sum(1 for c in candidates if c['arm']=='half_base')}")

    # 7. full_base (exact Step 1 few-shot prompt)
    prompts = []
    for x in inputs:
        ex = [f for f in fewshot if f["source"] == x["source"]]
        p = "Below, polished text is rewritten back into the way a person originally wrote it.\n\n"
        p += "".join(f"Polished: {f['polished']}\nOriginal: {f['original']}\n\n" for f in ex)
        prompts.append(p + f"Polished: {x['text']}\nOriginal:")
    outs = llm.generate(
        prompts,
        SamplingParams(n=N_SAMPLES, temperature=0.9, top_p=0.95, max_tokens=240, seed=5, stop=["\nPolished:", "\n\nPolished", "\n\n\n"]),
    )
    for x, o in zip(inputs, outs):
        for k, c in enumerate(o.outputs):
            full_t = clean_base_para(c.text)
            if len(full_t.split()) < 20:
                continue
            candidates.append({"id": x["id"], "arm": "full_base", "k": k, "text": full_t, "source": x["source"]})
    log(f"  full_base done: {sum(1 for c in candidates if c['arm']=='full_base')}")

    del llm
    free_gpu()
    return candidates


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

Think briefly, then end with one line in this exact JSON format:
VERDICT: {{"contradiction": false, "added": false, "dropped": false, "errors": false, "better_prose": "tie"}}"""


def run_stage_b(inputs, candidates):
    from vllm import LLM, SamplingParams

    orig_by_id = {x["id"]: x for x in inputs}
    # Local screen + deduplicate by (id, text_hash)
    screened = []
    seen = set()
    for c in candidates:
        orig = orig_by_id[c["id"]]["text"]
        h = digest(c["text"])
        c["sha256"] = h
        c["same_as_orig"] = (c["text"].strip() == orig.strip())
        c["word_edit_dist"] = round(word_edit_distance_ratio(orig, c["text"]), 4)
        c["local_fails"] = local_checks.check(orig, c["text"]) if not c["same_as_orig"] else ["unchanged"]
        c["local_pass"] = (len(c["local_fails"]) == 0)
        key = (c["id"], h)
        if c["local_pass"] and key not in seen:
            seen.add(key)
            screened.append((c["id"], h, orig, c["text"]))

    write_jsonl(O / "candidates.jsonl", candidates)
    log(f"Stage B: {len(candidates)} total candidates -> {len(screened)} unique locally-valid to judge.")

    if not screened:
        write_jsonl(O / "judged.jsonl", [])
        return

    INSTRUCT, _ = select_models()
    llm = LLM(INSTRUCT, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.88, seed=0)
    tok = llm.get_tokenizer()
    rng = random.Random(20261219)

    chats = []
    meta = []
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
                enable_thinking=True,
            )
        )
        meta.append((pid, h, flip))

    t0 = time.time()
    outs = llm.generate(chats, SamplingParams(temperature=0.0, max_tokens=1536, seed=0))
    judged = []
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
                cand_is_a = flip
                if (bp == "A" and cand_is_a) or (bp == "B" and not cand_is_a):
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


def run_stage_c(inputs, candidates):
    log("Stage C: Preparing Smaug E4B...")
    subprocess.run([sys.executable, str(D / "smaug_setup.py")], cwd=str(D), check=True)
    os.chdir(str(D))

    from transformers import AutoModel, AutoTokenizer
    import importlib
    from smaug_setup import REV, verify

    verify()
    opts = {"local_files_only": True, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained("./smaug", **opts)
    model = AutoModel.from_pretrained("./smaug", dtype=torch.bfloat16, **opts).cuda().eval()
    module = type(model).__module__
    scoring = importlib.import_module(module.rsplit(".", 1)[0] + ".scoring")

    # Collect unique texts: all 60 originals + all locally-valid candidates
    unique = {}
    for x in inputs:
        unique[digest(x["text"])] = x["text"]
    for c in candidates:
        if c.get("local_pass"):
            unique[c["sha256"]] = c["text"]

    hashes = list(unique.keys())
    texts = [scoring.norm_text(unique[h]) for h in hashes]
    log(f"Stage C: Scoring {len(hashes)} unique texts with Smaug E4B...")

    # Batch forward using exact same logic as scale_smaug.BatchSmaug
    f_lin = torch.linspace(0, 1, model.config.num_share_buckets, device=model.device)
    proj = torch.stack(
        [
            (1 - 2 * f_lin).clamp_min(0),
            (1 - 2 * (f_lin - 0.5).abs()).clamp_min(0),
            (2 * f_lin - 1).clamp_min(0),
        ],
        dim=1,
    )

    from itertools import groupby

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


def main():
    log("Frontier job start")
    inputs = read_jsonl(D / "data/inputs.jsonl")
    fewshot = read_jsonl(D / "data/fewshot.jsonl")
    log(f"Loaded {len(inputs)} inputs, {len(fewshot)} fewshot examples.")
    candidates = run_stage_a(inputs, fewshot)
    run_stage_b(inputs, candidates)
    run_stage_c(inputs, candidates)
    log("ALL DONE")


if __name__ == "__main__":
    main()
