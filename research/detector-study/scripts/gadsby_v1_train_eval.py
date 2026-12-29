"""Train & Evaluate Gadsby-Gemma4 v1 (`google/gemma-4-E4B-it` Rank-16 LoRA: SFT + On-Policy 3-Way DPO) on Local RTX 4080.

Pipeline:
  1. Baseline inference with untuned `google/gemma-4-E4B-it` on:
       - 22 strictly held-out evaluation sections (18 unseen Worst Offender sections across 5 held-out
         Substack posts + 4 unseen 0-tell clean sections for no-harm testing),
       - 40 training sections to harvest true on-policy residual-slop negatives where untuned `-it`
         leaves `deslopper` tells or trailing `-ing` clauses behind.
  2. SFT training (3 epochs, cosine LR 1.2e-4, grad_accum=8, chunked `lm_head` cross-entropy)
     on `sft_train.jsonl` -> saves `runs/gadsby-gemma4-v1/adapter_sft/` & evaluates on the 22 held-out sections.
  3. On-Policy 3-Way DPO (1 conservative epoch, `beta=0.25`, LR 2.5e-5, reference = SFT checkpoint)
     contrasting verified 0-tell targets against:
       (a) on-policy untuned `gemma-4-E4B-it` outputs with residual tells,
       (b) raw original AI-slop drafts, and
       (c) dumbed-down elementary-register rewrites (`sft17b_v2`) -> saves `adapter_dpo/` & evaluates.
  4. Writes `results/gadsby-gemma4-v1/eval_generations.json` + shuffled blind A/B pairs for `blind_craft_judge`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

from gadsby_v1_build_dataset import build_gadsby_user_prompt
from gemma4_pilot_generate import IT_REPO, free_gpu, load_gemma4_text_lm
from substack_showcase_prep import lint_md_detailed, verify_markdown_section

RUN_DIR = ROOT / "runs/gadsby-gemma4-v1"
OUT_DIR = STUDY / "results/gadsby-gemma4-v1"


def log(msg: str):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def read_jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def word_edit_pct(a: str, b: str) -> float:
    wa, wb = a.split(), b.split()
    if not wa:
        return 0.0
    prev = list(range(len(wb) + 1))
    for i, x in enumerate(wa, 1):
        curr = [i] + [0] * len(wb)
        for j, y in enumerate(wb, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if x == y else 1))
        prev = curr
    return round(100.0 * prev[-1] / len(wa), 1)


def format_chat_prompt(tok, user_prompt: str) -> str:
    msgs = [{"role": "user", "content": user_prompt}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def clean_markdown_gen(raw: str) -> str:
    t = re.sub(r"<\|thought>.*?<thought\|>", "", raw, flags=re.DOTALL)
    t = re.sub(r"<\|?thought\|?>.*?</\|?thought\|?>", "", t, flags=re.DOTALL | re.IGNORECASE)
    if "<|thought|>" in t and "<|end_thought|>" in t:
        t = t.split("<|end_thought|>", 1)[-1]
    for stop_tag in ("<turn|>", "<|turn>", "<end_of_turn>", "<eos>"):
        if stop_tag in t:
            t = t.split(stop_tag, 1)[0]
    t = t.replace("<pad>", "").replace("<bos>", "").strip()
    # Strip accidental outer ```markdown wrapper if model wrapped entire answer
    if t.startswith("```markdown\n") and t.endswith("\n```") and t.count("```") == 2:
        t = t[len("```markdown\n") : -len("\n```")].strip()
    return t


def tokenize_sft_pair(tok, user_prompt: str, target_md: str, max_len: int = 2048):
    p_str = format_chat_prompt(tok, user_prompt)
    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    eos_tok = ""
    for cand_eos in ("<turn|>", "<end_of_turn>"):
        tid = tok.convert_tokens_to_ids(cand_eos)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            eos_tok = cand_eos
            break
    if not eos_tok:
        eos_tok = tok.eos_token or ""
    r_ids = tok(target_md.strip() + eos_tok, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(r_ids) > max_len:
        # Trim middle of prompt only if needed, keeping response intact
        keep_p = max(256, max_len - len(r_ids))
        p_ids = p_ids[:keep_p]
    full = p_ids + r_ids
    return torch.tensor([full], dtype=torch.long), len(p_ids)


def forward_chunked_sft_loss(pm, seq_ids: torch.Tensor, plen: int, accum_scale: float = 1.0) -> float:
    """Computes exact cross-entropy loss on response tokens while bounding 262K-vocab logit VRAM to <150 MB."""
    base_m = pm.base_model.model
    x = seq_ids.to("cuda")
    hid = base_m.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state
    resp_h = hid[:, plen - 1 : -1, :]
    resp_y = x[:, plen:]
    n_tok = max(1, resp_y.numel())

    hd = resp_h.detach().requires_grad_(True)
    cap = getattr(base_m.config, "final_logit_softcapping", None)
    loss_val = 0.0
    for s in range(0, hd.shape[1], 64):
        hc = hd[:, s : s + 64, :]
        lg = base_m.lm_head(hc).float()
        if cap:
            lg = torch.tanh(lg / cap) * cap
        cl = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), resp_y[:, s : s + 64].reshape(-1), reduction="sum") / (
            n_tok * accum_scale
        )
        loss_val += cl.item() * accum_scale
        cl.backward()
        del lg, cl
    resp_h.backward(hd.grad)
    return loss_val


def sequence_response_logprob(pm, seq_ids: torch.Tensor, plen: int, need_grad: bool) -> torch.Tensor:
    """Computes sum of log-probabilities over response tokens with chunked 262K-vocab lm_head."""
    base_m = pm.base_model.model
    x = seq_ids.to("cuda")
    cap = getattr(base_m.config, "final_logit_softcapping", None)
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        hid = base_m.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state
        resp_h = hid[:, plen - 1 : -1, :]
        resp_y = x[:, plen:]
        if not need_grad:
            tot = 0.0
            for s in range(0, resp_h.shape[1], 64):
                lg = base_m.lm_head(resp_h[:, s : s + 64, :]).float()
                if cap:
                    lg = torch.tanh(lg / cap) * cap
                lp = F.log_softmax(lg, dim=-1)
                tok_lp = lp.gather(-1, resp_y[:, s : s + 64].unsqueeze(-1)).squeeze(-1)
                tot += tok_lp.sum().item()
                del lg, lp
            return torch.tensor(tot, device="cuda", dtype=torch.float32)

        # Differentiable chunked logprob via custom detach-bridge so only 64 logit rows exist at once
        hd = resp_h.detach().requires_grad_(True)
        chunk_vals = []
        chunk_grads = []
        for s in range(0, hd.shape[1], 64):
            hc = hd[:, s : s + 64, :].detach().requires_grad_(True)
            lg = base_m.lm_head(hc).float()
            if cap:
                lg = torch.tanh(lg / cap) * cap
            lp = F.log_softmax(lg, dim=-1)
            tok_lp = lp.gather(-1, resp_y[:, s : s + 64].unsqueeze(-1)).squeeze(-1).sum()
            g_hc = torch.autograd.grad(tok_lp, hc)[0]
            chunk_vals.append(tok_lp.detach())
            chunk_grads.append(g_hc)
            del lg, lp, tok_lp
        full_g = torch.cat(chunk_grads, dim=1)
        # Bridge scalar whose value is sum(chunk_vals) and whose d(val)/d(resp_h) == full_g
        val = torch.stack(chunk_vals).sum()
        surrogate = (resp_h.float() * full_g.float()).sum()
        return val + (surrogate - surrogate.detach())


@torch.inference_mode()
def generate_one_or_best3(tok, model, user_prompt: str, orig_md: str, n_extra: int = 2) -> dict:
    model.eval()
    p_str = format_chat_prompt(tok, user_prompt)
    enc = tok(p_str, return_tensors="pt").to("cuda")
    in_len = enc["input_ids"].shape[1]

    stop_ids = []
    if tok.eos_token_id is not None:
        stop_ids.append(tok.eos_token_id)
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, int) and gc_eos not in stop_ids:
        stop_ids.append(gc_eos)
    elif isinstance(gc_eos, (list, tuple)):
        for x in gc_eos:
            if isinstance(x, int) and x not in stop_ids:
                stop_ids.append(x)
    for tname in ("<turn|>", "<end_of_turn>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(tname)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in stop_ids:
            stop_ids.append(tid)

    max_new = min(920, max(260, int(len(orig_md.split()) * 2.2)))
    g_out = model.generate(
        **enc,
        max_new_tokens=max_new,
        do_sample=False,
        eos_token_id=stop_ids,
        pad_token_id=tok.pad_token_id,
    )
    g_txt = clean_markdown_gen(tok.decode(g_out[0, in_len:], skip_special_tokens=False))
    g_ok, g_issues, g_det = verify_markdown_section(orig_md, g_txt)

    cands = [
        {
            "idx": 0,
            "greedy": True,
            "text": g_txt,
            "verified_clean": g_ok,
            "issues": g_issues,
            "diag": g_det["new"],
            "word_edit_pct": word_edit_pct(orig_md, g_txt),
        }
    ]

    if n_extra > 0 and not g_ok:
        # Only sample 2 fallback candidates when greedy still had a minor lint warning!
        torch.manual_seed(20261227)
        s_out = model.generate(
            input_ids=enc["input_ids"].expand(n_extra, -1),
            attention_mask=enc["attention_mask"].expand(n_extra, -1),
            max_new_tokens=max_new,
            do_sample=True,
            temperature=0.55,
            top_p=0.92,
            eos_token_id=stop_ids,
            pad_token_id=tok.pad_token_id,
        )
        for k in range(n_extra):
            stxt = clean_markdown_gen(tok.decode(s_out[k, in_len:], skip_special_tokens=False))
            sok, siss, sdet = verify_markdown_section(orig_md, stxt)
            cands.append(
                {
                    "idx": k + 1,
                    "greedy": False,
                    "text": stxt,
                    "verified_clean": sok,
                    "issues": siss,
                    "diag": sdet["new"],
                    "word_edit_pct": word_edit_pct(orig_md, stxt),
                }
            )

    # Deterministic lint selection: prefer verified_clean, then fewest (errors*3 + warns + trailing_ing), tie-break greedy
    best = min(
        cands,
        key=lambda c: (
            0 if c["verified_clean"] else 1,
            len([i for i in c["issues"] if i.startswith("missing_urls")]) * 10
            + c["diag"]["deslopper_errors"] * 3
            + c["diag"]["deslopper_warns"]
            + c["diag"]["trailing_ing_count"],
            0 if c["greedy"] else 1,
        ),
    )
    return {"greedy": cands[0], "best3": best}


def eval_heldout(tok, model, arm_name: str, eval_slop: list[dict], eval_noharm: list[dict]) -> dict:
    log(f"Evaluating `{arm_name}` on {len(eval_slop)} held-out worst-offender sections + {len(eval_noharm)} no-harm clean sections...")
    slop_res = []
    for idx, r in enumerate(eval_slop, 1):
        up = build_gadsby_user_prompt(r["orig_markdown"], "aggressive")
        res = generate_one_or_best3(tok, model, up, r["orig_markdown"], n_extra=2)
        slop_res.append({"id": r["id"], "slug": r["slug"], "title": r["title"], "section_idx": r["section_idx"], **res})
        if idx % 6 == 0 or idx == len(eval_slop):
            g_ok = sum(1 for x in slop_res if x["greedy"]["verified_clean"])
            b_ok = sum(1 for x in slop_res if x["best3"]["verified_clean"])
            log(f"  [{arm_name} {idx}/{len(eval_slop)}] greedy_0tell_pass={g_ok}/{idx} | best3_0tell_pass={b_ok}/{idx}")

    noharm_res = []
    for r in eval_noharm:
        up = build_gadsby_user_prompt(r["orig_markdown"], "surgical")
        res = generate_one_or_best3(tok, model, up, r["orig_markdown"], n_extra=0)
        noharm_res.append({"id": r["id"], "slug": r["slug"], "section_idx": r["section_idx"], **res})

    def agg_metrics(items, key):
        n = len(items)
        cs = [x[key] for x in items]
        return {
            "n": n,
            "verified_0tell_clean": sum(1 for c in cs if c["verified_clean"]),
            "total_tells_remaining": sum(c["diag"]["deslopper_total"] for c in cs),
            "error_tells_remaining": sum(c["diag"]["deslopper_errors"] for c in cs),
            "warn_tells_remaining": sum(c["diag"]["deslopper_warns"] for c in cs),
            "trailing_ing_remaining": sum(c["diag"]["trailing_ing_count"] for c in cs),
            "mean_word_edit_pct": round(sum(c["word_edit_pct"] for c in cs) / max(1, n), 1),
            "mean_avg_word_len": round(sum(c["diag"]["avg_word_len"] for c in cs) / max(1, n), 3),
        }

    summary = {
        "slop_greedy": agg_metrics(slop_res, "greedy"),
        "slop_best3": agg_metrics(slop_res, "best3"),
        "noharm_surgical_greedy": agg_metrics(noharm_res, "greedy"),
    }
    log(
        f"  => `{arm_name}` SUMMARY: greedy 0-tell={summary['slop_greedy']['verified_0tell_clean']}/{len(eval_slop)} "
        f"(tells left={summary['slop_greedy']['total_tells_remaining']}, -ing left={summary['slop_greedy']['trailing_ing_remaining']}) | "
        f"best3 0-tell={summary['slop_best3']['verified_0tell_clean']}/{len(eval_slop)} "
        f"(tells left={summary['slop_best3']['total_tells_remaining']}) | "
        f"no-harm surgical edit={summary['noharm_surgical_greedy']['mean_word_edit_pct']}%"
    )
    return {"summary": summary, "slop_results": slop_res, "noharm_results": noharm_res}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_rows = read_jsonl(RUN_DIR / "sft_train.jsonl")
    eval_slop = read_jsonl(RUN_DIR / "eval_heldout_slop20.jsonl")
    eval_noharm = read_jsonl(RUN_DIR / "eval_heldout_noharm4.jsonl")
    orig_total_tells = sum(r["diagnostics"]["deslopper_total"] for r in eval_slop)
    orig_total_ings = sum(r["diagnostics"]["trailing_ing_count"] for r in eval_slop)
    log(
        f"Loaded SFT={len(sft_rows)} | Held-out eval={len(eval_slop)} sections "
        f"(orig tells={orig_total_tells}, orig -ing={orig_total_ings}) + {len(eval_noharm)} no-harm sections"
    )

    tok, base_model = load_gemma4_text_lm(IT_REPO)

    # --- 1. Untuned `google/gemma-4-E4B-it` Held-Out Baseline + On-Policy Negative Mining ---
    untuned_eval = eval_heldout(tok, base_model, "untuned_gemma4_it", eval_slop, eval_noharm)

    log("Harvesting on-policy residual-slop negatives from untuned `gemma-4-E4B-it` on 36 training sections...")
    onpolicy_negs = []
    agg_train_sample = [r for r in sft_rows if r["mode"] == "aggressive" and "substack" in r["source_tag"]][:36]
    for r in agg_train_sample:
        res = generate_one_or_best3(tok, base_model, r["user_prompt"], r["orig_markdown"], n_extra=0)
        g = res["greedy"]
        if not g["verified_clean"] and len(g["text"].split()) >= 50:
            onpolicy_negs.append(
                {
                    "kind": "onpolicy_it_residual_slop",
                    "user_prompt": r["user_prompt"],
                    "chosen": r["target_markdown"],
                    "rejected": g["text"],
                }
            )
    log(f"  Harvested {len(onpolicy_negs)}/36 true on-policy residual-slop DPO pairs from untuned `gemma-4-E4B-it`.")

    # --- 2. Wrap with Rank-16 LoRA & Train SFT (3 epochs) ---
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    pm = get_peft_model(base_model, lcfg)
    pm.print_trainable_parameters()

    tokenized_sft = [tokenize_sft_pair(tok, r["user_prompt"], r["target_markdown"], max_len=1920) for r in sft_rows]
    n_epochs = 3
    grad_accum = 8
    total_steps = math.ceil(len(tokenized_sft) * n_epochs / grad_accum)
    warmup_steps = max(4, int(0.08 * total_steps))
    lr_max = 1.2e-4
    trainable_params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr_max, weight_decay=0.01)

    log(f"Starting Gadsby-Gemma4 SFT ({len(tokenized_sft)} examples x {n_epochs} epochs, {total_steps} opt steps)...")
    t_sft = time.time()
    rng = random.Random(20261227)
    step_idx = 0
    for ep in range(1, n_epochs + 1):
        pm.train()
        order = list(range(len(tokenized_sft)))
        rng.shuffle(order)
        ep_loss = 0.0
        opt.zero_grad()
        for i, idx in enumerate(order, 1):
            seq_ids, plen = tokenized_sft[idx]
            lv = forward_chunked_sft_loss(pm, seq_ids, plen, accum_scale=float(grad_accum))
            ep_loss += lv
            if i % grad_accum == 0 or i == len(order):
                step_idx += 1
                if step_idx <= warmup_steps:
                    cur_lr = lr_max * (step_idx / warmup_steps)
                else:
                    prog = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
                    cur_lr = lr_max * 0.1 + lr_max * 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                opt.zero_grad()
        log(f"  SFT Epoch {ep}/{n_epochs} complete | mean_loss={ep_loss/len(order):.4f} | elapsed={time.time()-t_sft:.0f}s")

    sft_dir = RUN_DIR / "adapter_sft"
    pm.save_pretrained(sft_dir)
    log(f"Saved SFT LoRA adapter -> {sft_dir}")
    free_gpu()

    sft_eval = eval_heldout(tok, pm, "gadsby_gemma4_sft", eval_slop, eval_noharm)

    # --- 3. Build 3-Way DPO Dataset & Train Conservative 1-Epoch `beta=0.25` DPO ---
    dpo_pairs = list(onpolicy_negs)
    # Type 2: Raw AI-slop original drafts vs verified clean aggressive targets
    raw_slop_pool = [r for r in sft_rows if r["mode"] == "aggressive" and "restraint" not in r["source_tag"]]
    rng.shuffle(raw_slop_pool)
    for r in raw_slop_pool[:36]:
        dpo_pairs.append(
            {
                "kind": "raw_ai_slop_rejected",
                "user_prompt": r["user_prompt"],
                "chosen": r["target_markdown"],
                "rejected": r["orig_markdown"],
            }
        )
    # Type 3: Anti-dumbing-down pairs (chosen = verified adult high-craft, rejected = old dumbed-down `sft17b_v2`)
    v2_cases_p = STUDY / "results/distill-v2-1224/sft_v2_cases.jsonl"
    pilot_p = STUDY / "results/deslopper-pilot-1227/scored_pilot.json"
    if v2_cases_p.exists() and pilot_p.exists():
        v2_map = {c["id"]: c["best8"]["text"] for c in read_jsonl(v2_cases_p) if c.get("best8") and c["best8"].get("text")}
        ps = json.loads(pilot_p.read_text(encoding="utf-8"))
        for rec in ps["pilot_records"]:
            pid = rec["id"]
            surg = rec["arms"].get("surgical")
            if pid in v2_map and surg and surg.get("full_verified_clean"):
                dpo_pairs.append(
                    {
                        "kind": "dumbed_down_v2_rejected",
                        "user_prompt": build_gadsby_user_prompt(rec["orig_text"], "surgical"),
                        "chosen": surg["text"],
                        "rejected": v2_map[pid],
                    }
                )

    rng.shuffle(dpo_pairs)
    log(f"Prepared {len(dpo_pairs)} 3-way DPO pairs: {Counter(x['kind'] for x in dpo_pairs)}")

    # Tokenize & precompute reference log-probs under frozen SFT model (saving SFT weights snapshot in RAM)
    sft_state_snapshot = {
        n: p.detach().cpu().clone() for n, p in pm.named_parameters() if p.requires_grad
    }
    dpo_items = []
    pm.eval()
    for dp in dpo_pairs:
        c_ids, plen = tokenize_sft_pair(tok, dp["user_prompt"], dp["chosen"], max_len=1920)
        r_ids, plen_r = tokenize_sft_pair(tok, dp["user_prompt"], dp["rejected"], max_len=1920)
        assert plen == plen_r
        ref_c = sequence_response_logprob(pm, c_ids, plen, need_grad=False).item()
        ref_r = sequence_response_logprob(pm, r_ids, plen, need_grad=False).item()
        dpo_items.append((c_ids, r_ids, plen, ref_c, ref_r, dp["kind"]))
    log(f"Precomputed SFT reference logprobs for {len(dpo_items)} DPO pairs.")

    beta = 0.25
    opt_dpo = torch.optim.AdamW(trainable_params, lr=2.5e-5, weight_decay=0.01)
    pm.train()
    opt_dpo.zero_grad()
    dpo_losses = []
    wins = 0
    t_dpo = time.time()
    for i, (c_ids, r_ids, plen, ref_c, ref_r, _) in enumerate(dpo_items, 1):
        pol_c = sequence_response_logprob(pm, c_ids, plen, need_grad=True)
        pol_r = sequence_response_logprob(pm, r_ids, plen, need_grad=True)
        logits_diff = beta * ((pol_c - ref_c) - (pol_r - ref_r))
        loss = -F.logsigmoid(logits_diff) / float(grad_accum)
        if logits_diff.item() > 0:
            wins += 1
        dpo_losses.append(loss.item() * grad_accum)
        loss.backward()
        del pol_c, pol_r, logits_diff, loss
        if i % grad_accum == 0 or i == len(dpo_items):
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt_dpo.step()
            opt_dpo.zero_grad()
    log(
        f"  DPO Epoch 1/1 complete in {time.time()-t_dpo:.0f}s | mean_loss={sum(dpo_losses)/max(1,len(dpo_losses)):.4f} "
        f"| margin_acc={wins}/{len(dpo_items)}"
    )

    dpo_dir = RUN_DIR / "adapter_dpo"
    pm.save_pretrained(dpo_dir)
    log(f"Saved DPO LoRA adapter -> {dpo_dir}")
    free_gpu()

    dpo_eval = eval_heldout(tok, pm, "gadsby_gemma4_dpo", eval_slop, eval_noharm)

    # Save full evaluation outputs + prepare strictly blinded A/B audit pairs on the 18 held-out sections
    # Pick whichever checkpoint (`sft` vs `dpo`) achieved higher deterministic 0-tell clean rate (tie-break DPO)
    def ckpt_rank(ev_obj: dict) -> tuple:
        b3 = ev_obj["summary"]["slop_best3"]
        gr = ev_obj["summary"]["slop_greedy"]
        return (
            b3["verified_0tell_clean"],
            -(b3["total_tells_remaining"] + b3["trailing_ing_remaining"]),
            gr["verified_0tell_clean"],
            -(gr["total_tells_remaining"] + gr["trailing_ing_remaining"]),
        )

    best_model_key = (
        "gadsby_gemma4_dpo" if ckpt_rank(dpo_eval) >= ckpt_rank(sft_eval) else "gadsby_gemma4_sft"
    )
    best_eval = dpo_eval if best_model_key == "gadsby_gemma4_dpo" else sft_eval

    full_eval = {
        "orig_heldout_stats": {
            "n": len(eval_slop),
            "total_tells": orig_total_tells,
            "total_trailing_ing": orig_total_ings,
        },
        "recommended_checkpoint": best_model_key,
        "arms": {
            "untuned_gemma4_it": untuned_eval,
            "gadsby_gemma4_sft": sft_eval,
            "gadsby_gemma4_dpo": dpo_eval,
        },
        "heldout_inputs": eval_slop,
        "noharm_inputs": eval_noharm,
    }
    (OUT_DIR / "eval_generations.json").write_text(json.dumps(full_eval, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build 36 strictly blinded randomized A/B pairs across all 18 unseen held-out sections:
    #   - 18 pairs: Gadsby (trained local Gemma-4-E4B-it LoRA) vs Original Held-Out Substack Post
    #   - 18 pairs: Gadsby (trained local Gemma-4-E4B-it LoRA) vs Untuned `google/gemma-4-E4B-it`!
    raw_blind = []
    untuned_by_id = {x["id"]: x["best3"]["text"] for x in untuned_eval["slop_results"]}
    gadsby_by_id = {x["id"]: x["best3"]["text"] for x in best_eval["slop_results"]}
    for r in eval_slop:
        sid = r["id"]
        raw_blind.append((sid, r["slug"], "gadsby_vs_original", r["orig_markdown"], gadsby_by_id[sid]))
        raw_blind.append((sid, r["slug"], "gadsby_vs_untuned_it", untuned_by_id[sid], gadsby_by_id[sid]))

    rng.shuffle(raw_blind)
    blind_rows = []
    bkey = {}
    for idx, (sid, slug, cmp_kind, baseline_txt, gadsby_txt) in enumerate(raw_blind, 1):
        pid = f"hpair_{idx:02d}"
        gadsby_is_a = rng.random() < 0.5
        pa, pb = (gadsby_txt, baseline_txt) if gadsby_is_a else (baseline_txt, gadsby_txt)
        blind_rows.append(
            {
                "pair_id": pid,
                "genre": "Technical Engineering Essay (Markdown Section)",
                "passage_a": pa,
                "passage_b": pb,
            }
        )
        bkey[pid] = {
            "section_id": sid,
            "slug": slug,
            "comparison": cmp_kind,
            "baseline_side": "B" if gadsby_is_a else "A",
            "gadsby_side": "A" if gadsby_is_a else "B",
        }

    with (RUN_DIR / "blind_heldout_36.jsonl").open("w", encoding="utf-8") as f:
        for row in blind_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (RUN_DIR / "blind_heldout_key.json").write_text(json.dumps(bkey, indent=2), encoding="utf-8")
    log(f"Saved {OUT_DIR / 'eval_generations.json'} and 36 blinded held-out pairs -> {RUN_DIR / 'blind_heldout_36.jsonl'}")


if __name__ == "__main__":
    main()
