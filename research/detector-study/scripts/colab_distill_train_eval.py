"""Colab L4 job: Train Qwen3-1.7B-Base LoRA (SFT + Fidelity-Aware DPO) and evaluate on 60 frozen held-out passages.

Runs from /content/distill_train with:
  data/sft_train.jsonl
  data/dpo_train.jsonl
  data/heldout_inputs.jsonl  (the 60 frozen Step 2 passages!)
  data/fewshot.jsonl
  local_checks.py
  smaug_setup.py

Evaluates 3 small-model arms on the 60 frozen held-out passages (1 greedy + 7 sampled = 8/passage):
  1. base17b_fewshot  (untuned Qwen/Qwen3-1.7B-Base few-shot baseline)
  2. sft17b           (Qwen/Qwen3-1.7B-Base + SFT LoRA, zero-shot prompt)
  3. dpo17b           (Qwen/Qwen3-1.7B-Base + SFT + Fidelity-Aware DPO LoRA, zero-shot prompt)

Scores all locally-valid held-out generations + 60 originals with Smaug E4B,
and saves adapters + generations under /content/distill_train/out/.
"""

import copy
import gc
import hashlib
import importlib
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time
from itertools import groupby

import numpy as np
import torch
import torch.nn.functional as F

D = pathlib.Path("/content/distill_train")
O = D / "out"
O.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(D))

import local_checks

BASE_MODEL = "Qwen/Qwen3-1.7B-Base"
PROMPT_TEMPLATE = (
    "Rewrite the following passage in plain, natural human prose while keeping every fact, "
    "name, number, and meaning intact.\n\n"
    "Passage:\n{orig}\n\n"
    "Rewrite:\n"
)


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


def clean_gen(raw: str) -> str:
    t = raw.strip().split("\nPolished:")[0].split("\n\nPolished")[0].split("\nPassage:")[0].split("\n\n")[0]
    return " ".join(t.split()).strip()


@torch.inference_mode()
def generate_arm(model, tokenizer, heldout, arm_name, fewshot=None, batch_size=12):
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts = []
    for x in heldout:
        if fewshot is not None:
            ex = [f for f in fewshot if f["source"] == x["source"]]
            p = "Below, polished text is rewritten back into the way a person originally wrote it.\n\n"
            p += "".join(f"Polished: {f['polished']}\nOriginal: {f['original']}\n\n" for f in ex)
            prompts.append(p + f"Polished: {x['text']}\nOriginal:")
        else:
            prompts.append(PROMPT_TEMPLATE.format(orig=x["text"]))

    rows = []
    # k=0: greedy; k=1..7: sampled (temp=0.8, top_p=0.95)
    for mode, n_draws, do_sample, temp in (("greedy", 1, False, 1.0), ("sample", 7, True, 0.8)):
        for start in range(0, len(heldout), batch_size):
            batch_x = heldout[start : start + batch_size]
            batch_p = prompts[start : start + batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
            in_len = enc["input_ids"].shape[1]
            for draw in range(n_draws):
                k = 0 if mode == "greedy" else (draw + 1)
                torch.manual_seed(1000 + k)
                gen_kwargs = dict(
                    max_new_tokens=220,
                    do_sample=do_sample,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                if do_sample:
                    gen_kwargs["temperature"] = temp
                    gen_kwargs["top_p"] = 0.95
                out_ids = model.generate(**enc, **gen_kwargs)
                for i, x in enumerate(batch_x):
                    txt = tokenizer.decode(out_ids[i, in_len:], skip_special_tokens=True)
                    cand = clean_gen(txt)
                    orig = x["text"]
                    fails = local_checks.check(orig, cand) if cand.strip() != orig.strip() else ["unchanged"]
                    rows.append(
                        {
                            "id": x["id"],
                            "source": x["source"],
                            "arm": arm_name,
                            "k": k,
                            "greedy": (k == 0),
                            "text": cand,
                            "sha256": digest(cand),
                            "word_edit_dist": round(word_edit_distance_ratio(orig, cand), 4),
                            "local_fails": fails,
                            "local_pass": (len(fails) == 0),
                        }
                    )
    n_lp = sum(1 for r in rows if r["local_pass"])
    n_g_lp = sum(1 for r in rows if r["greedy"] and r["local_pass"])
    log(f"  {arm_name}: generated {len(rows)} rows (local_pass={n_lp}/{len(rows)}, greedy_pass={n_g_lp}/{len(heldout)})")
    return rows


def train_sft(model, tokenizer, sft_rows, epochs=3, lr=2e-4, grad_accum=4):
    """Completion-only causal LM SFT with LoRA."""
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(sft_rows) * epochs / grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=lr * 0.1)

    eos = tokenizer.eos_token or ""
    rng = random.Random(20261219)
    step = 0
    optimizer.zero_grad()

    for ep in range(1, epochs + 1):
        order = list(range(len(sft_rows)))
        rng.shuffle(order)
        ep_loss = 0.0
        for idx_pos, idx in enumerate(order, 1):
            r = sft_rows[idx]
            p_ids = tokenizer(r["prompt"], add_special_tokens=True)["input_ids"]
            c_ids = tokenizer(r["completion"] + eos, add_special_tokens=False)["input_ids"]
            ids = p_ids + c_ids
            labels = [-100] * len(p_ids) + c_ids
            input_t = torch.tensor([ids], dtype=torch.long, device="cuda")
            label_t = torch.tensor([labels], dtype=torch.long, device="cuda")
            loss = model(input_ids=input_t, labels=label_t).loss / grad_accum
            loss.backward()
            ep_loss += loss.item() * grad_accum
            if idx_pos % grad_accum == 0 or idx_pos == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
        log(f"  SFT epoch {ep}/{epochs}: mean_loss={ep_loss / len(order):.4f} (steps={step})")


def seq_logprob(model, prompt_ids, comp_ids):
    ids = prompt_ids + comp_ids
    input_t = torch.tensor([ids], dtype=torch.long, device="cuda")
    logits = model(input_ids=input_t).logits[0, len(prompt_ids) - 1 : len(ids) - 1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    target = torch.tensor(comp_ids, dtype=torch.long, device="cuda")
    return logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum()


def train_dpo(model, tokenizer, dpo_rows, epochs=2, lr=2e-5, beta=0.1, grad_accum=4):
    """Offline DPO using the SFT checkpoint as frozen reference (precomputed ref logprobs)."""
    if not dpo_rows:
        log("  DPO skipped: 0 pairs.")
        return
    eos = tokenizer.eos_token or ""
    # Precompute frozen SFT reference logprobs before updating weights
    model.eval()
    cached = []
    with torch.inference_mode():
        for r in dpo_rows:
            p_ids = tokenizer(r["prompt"], add_special_tokens=True)["input_ids"]
            w_ids = tokenizer(r["chosen"] + eos, add_special_tokens=False)["input_ids"]
            l_ids = tokenizer(r["rejected"] + eos, add_special_tokens=False)["input_ids"]
            ref_w = seq_logprob(model, p_ids, w_ids).item()
            ref_l = seq_logprob(model, p_ids, l_ids).item()
            cached.append((p_ids, w_ids, l_ids, ref_w, ref_l))
    log(f"  DPO precomputed reference logprobs for {len(cached)} pairs.")

    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(cached) * epochs / grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=lr * 0.1)

    rng = random.Random(20261220)
    optimizer.zero_grad()
    for ep in range(1, epochs + 1):
        order = list(range(len(cached)))
        rng.shuffle(order)
        ep_loss = 0.0
        ep_acc = 0
        for idx_pos, idx in enumerate(order, 1):
            p_ids, w_ids, l_ids, ref_w, ref_l = cached[idx]
            pi_w = seq_logprob(model, p_ids, w_ids)
            pi_l = seq_logprob(model, p_ids, l_ids)
            margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
            loss = -F.logsigmoid(margin) / grad_accum
            loss.backward()
            ep_loss += loss.item() * grad_accum
            if margin.item() > 0:
                ep_acc += 1
            if idx_pos % grad_accum == 0 or idx_pos == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        log(f"  DPO epoch {ep}/{epochs}: mean_loss={ep_loss / len(order):.4f}, pair_acc={ep_acc}/{len(order)}")


def score_smaug(heldout, all_gens):
    log("Stage 4: Preparing Smaug E4B...")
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

    unique = {x["sha256"]: x["text"] for x in heldout}
    for r in all_gens:
        if r["local_pass"]:
            unique[r["sha256"]] = r["text"]

    hashes = list(unique.keys())
    texts = [scoring.norm_text(unique[h]) for h in hashes]
    log(f"Stage 4: Scoring {len(hashes)} unique texts with Smaug E4B...")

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

    write_jsonl(O / "smaug_eval.jsonl", smaug_rows)
    log(f"Stage 4 done in {time.time()-t0:.0f}s: scored {len(smaug_rows)} texts.")


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sft_rows = read_jsonl(D / "data/sft_train.jsonl")
    dpo_rows = read_jsonl(D / "data/dpo_train.jsonl")
    heldout = read_jsonl(D / "data/heldout_inputs.jsonl")
    fewshot = read_jsonl(D / "data/fewshot.jsonl")
    log(f"Loaded SFT={len(sft_rows)}, DPO={len(dpo_rows)}, heldout={len(heldout)}")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).cuda()

    all_gens = []

    # 1. Untuned Qwen3-1.7B-Base few-shot baseline
    log("Stage 1: Evaluating untuned Qwen3-1.7B-Base few-shot...")
    all_gens.extend(generate_arm(model, tok, heldout, "base17b_fewshot", fewshot=fewshot))

    # 2. SFT LoRA
    log("Stage 2: Training SFT LoRA on Qwen3-1.7B-Base...")
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    train_sft(model, tok, sft_rows, epochs=4, lr=2e-4, grad_accum=4)
    model.save_pretrained(O / "adapter_sft")
    all_gens.extend(generate_arm(model, tok, heldout, "sft17b", fewshot=None))

    # 3. Fidelity-Aware DPO LoRA
    log("Stage 3: Training Fidelity-Aware DPO LoRA from SFT checkpoint...")
    train_dpo(model, tok, dpo_rows, epochs=3, lr=2e-5, beta=0.1, grad_accum=4)
    model.save_pretrained(O / "adapter_dpo")
    all_gens.extend(generate_arm(model, tok, heldout, "dpo17b", fewshot=None))

    write_jsonl(O / "heldout_gens.jsonl", all_gens)
    del model
    free_gpu()

    # 4. Score with Smaug E4B
    score_smaug(heldout, all_gens)
    log("ALL DONE")


if __name__ == "__main__":
    main()
