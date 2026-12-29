"""Clean-Room Apache-2.0 Training of Gadsby-Gemma4 (`adapter_sft` + `adapter_dpo`) on Local RTX 4080.

Provenance Contract:
  - 100% Apache-2.0 compatible: trained exclusively on `runs/gadsby-gemma4-apache2/sft_train.jsonl`
    (131 deduplicated, URL/code/asset-masked first-party public Substack pairs) over `google/gemma-4-E4B-it` (Apache-2.0).
  - ZERO noncommercial `EditLens` (`CC-BY-NC-4.0`) rows and ZERO private memoir rows in SFT or DPO.
  - 3-Way Clean-Room DPO (`beta=0.22`, 2 epochs) contrasts verified targets against:
      (1) on-policy `adapter_sft` outputs with residual tells/templates,
      (2) untuned `google/gemma-4-E4B-it` staccato/residual-slop outputs on the same Apache-2.0 training sections, and
      (3) raw unedited AI-slop training drafts.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/detector-study"
for p in (str(ROOT), str(STUDY / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cli.deslop import GadsbyEngine, has_bold_bullet_wall, has_structural_template, lint_markdown
from gadsby_v1_resume_dpo_eval import batch_greedy_generate, tokenize_dpo_pair
from gadsby_v1_train_eval import (
    format_chat_prompt,
    forward_chunked_sft_loss,
    log,
    read_jsonl,
    sequence_response_logprob,
    tokenize_sft_pair,
)
from gemma4_pilot_generate import IT_REPO, free_gpu, load_gemma4_text_lm

APACHE_DIR = ROOT / "runs/gadsby-gemma4-apache2"
V1_DIR = ROOT / "runs/gadsby-gemma4-v1"


def _has_residual_slop(orig_masked: str, cand_masked: str, mode: str) -> bool:
    if len(cand_masked.split()) < 40:
        return False
    d = lint_markdown(cand_masked)
    if d["deslopper_total"] > 0 or d["trailing_ing_count"] > 0 or d["ascii_emdashes"] > 0:
        return True
    if mode == "aggressive" and (has_structural_template(cand_masked) or has_bold_bullet_wall(cand_masked)):
        return True
    return False


def main() -> int:
    APACHE_DIR.mkdir(parents=True, exist_ok=True)
    sft_rows = read_jsonl(APACHE_DIR / "sft_train.jsonl")
    # Double-check clean-room provenance before touching GPU
    for r in sft_rows:
        assert not r["source_tag"].startswith("general_"), f"Forbidden NC row: {r['id']}"
        assert "molly" not in r["slug"].lower(), f"Forbidden private row: {r['id']}"

    log(f"Verified clean-room Apache-2.0 SFT dataset: {len(sft_rows)} masked pairs across {len({r['slug'] for r in sft_rows})} public posts.")
    tok, base_model = load_gemma4_text_lm(IT_REPO)

    # 1. Harvest 20 Apache-2.0 staccato/residual-slop negatives from untuned `google/gemma-4-E4B-it`
    agg_rows = [r for r in sft_rows if r["mode"] == "aggressive" and "restraint" not in r["source_tag"]]
    untuned_sample = agg_rows[:20]
    log(f"Mining untuned `gemma-4-E4B-it` staccato/residual-slop negatives on {len(untuned_sample)} training sections (batch_size=4)...")
    t_u = time.time()
    u_prompts = [format_chat_prompt(tok, r["user_prompt"]) for r in untuned_sample]
    u_origs = [r["orig_markdown"] for r in untuned_sample]
    u_txts = batch_greedy_generate(tok, base_model, u_prompts, u_origs, batch_size=4)
    untuned_negs = []
    for r, g_txt in zip(untuned_sample, u_txts):
        if g_txt.strip() and g_txt.strip() != r["target_markdown"].strip() and len(g_txt.split()) >= 40:
            untuned_negs.append(
                {
                    "kind": "untuned_it_staccato_or_slop",
                    "user_prompt": r["user_prompt"],
                    "chosen": r["target_markdown"],
                    "rejected": g_txt,
                }
            )
    log(f"  Mined {len(untuned_negs)}/{len(untuned_sample)} untuned Apache-2.0 negatives in {time.time()-t_u:.0f}s.")

    # 2. Wrap Rank-16 LoRA & Train 4 Epochs SFT (131 * 4 = 524 sequence updates, 66 opt steps)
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
    n_epochs = 4
    grad_accum = 8
    total_steps = math.ceil(len(tokenized_sft) * n_epochs / grad_accum)
    warmup_steps = max(4, int(0.08 * total_steps))
    lr_max = 1.2e-4
    trainable_params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr_max, weight_decay=0.01)

    log(f"Starting Clean-Room Apache-2.0 SFT ({len(tokenized_sft)} pairs x {n_epochs} epochs = {total_steps} opt steps)...")
    t_sft = time.time()
    rng = random.Random(20261228)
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

    sft_dir = APACHE_DIR / "adapter_sft"
    pm.save_pretrained(sft_dir)
    log(f"Saved clean-room SFT adapter -> {sft_dir}")
    free_gpu()

    # 3. Harvest SFT-on-policy residual-slop negatives across 44 aggressive training sections (batch_size=4)
    sft_mine_sample = agg_rows[:44]
    log(f"Mining SFT-on-policy residual-slop negatives from `adapter_sft` across {len(sft_mine_sample)} sections...")
    t_m = time.time()
    m_prompts = [format_chat_prompt(tok, r["user_prompt"]) for r in sft_mine_sample]
    m_origs = [r["orig_markdown"] for r in sft_mine_sample]
    m_txts = batch_greedy_generate(tok, pm, m_prompts, m_origs, batch_size=4)

    onpolicy_negs = []
    for r, g_txt in zip(sft_mine_sample, m_txts):
        if _has_residual_slop(r["orig_markdown"], g_txt, r["mode"]):
            onpolicy_negs.append(
                {
                    "kind": "onpolicy_sft_residual_slop",
                    "user_prompt": r["user_prompt"],
                    "chosen": r["target_markdown"],
                    "rejected": g_txt,
                }
            )
    log(f"  Harvested {len(onpolicy_negs)}/{len(sft_mine_sample)} SFT-on-policy residual-slop pairs in {time.time()-t_m:.0f}s.")

    # 4. Assemble 100% Apache-2.0 3-Way DPO Pairs & Train 2 Epochs (`beta=0.22`, `lr=3e-5`)
    dpo_pairs = list(onpolicy_negs) + list(untuned_negs)
    raw_pool = list(agg_rows)
    rng.shuffle(raw_pool)
    for r in raw_pool[:36]:
        dpo_pairs.append(
            {
                "kind": "raw_ai_slop_rejected",
                "user_prompt": r["user_prompt"],
                "chosen": r["target_markdown"],
                "rejected": r["orig_markdown"],
            }
        )
    rng.shuffle(dpo_pairs)
    log(f"Prepared {len(dpo_pairs)} 100% Apache-2.0 3-way DPO pairs: {Counter(x['kind'] for x in dpo_pairs)}")

    tokenized_dpo = []
    for dp in dpo_pairs:
        c_ids, r_ids, plen = tokenize_dpo_pair(tok, dp["user_prompt"], dp["chosen"], dp["rejected"], max_len=2200)
        tokenized_dpo.append((c_ids, r_ids, plen, dp["kind"]))

    pm.eval()
    t_ref = time.time()
    dpo_items = []
    for c_ids, r_ids, plen, kind in tokenized_dpo:
        ref_c = sequence_response_logprob(pm, c_ids, plen, need_grad=False).item()
        ref_r = sequence_response_logprob(pm, r_ids, plen, need_grad=False).item()
        dpo_items.append((c_ids, r_ids, plen, ref_c, ref_r, kind))
    log(f"Precomputed SFT reference logprobs for {len(dpo_items)} DPO pairs in {time.time()-t_ref:.0f}s.")

    beta = 0.22
    dpo_epochs = 2
    total_dpo_steps = math.ceil(len(dpo_items) * dpo_epochs / grad_accum)
    lr_dpo = 3.0e-5
    opt_dpo = torch.optim.AdamW(trainable_params, lr=lr_dpo, weight_decay=0.01)

    t_dpo = time.time()
    dpo_step = 0
    for ep in range(1, dpo_epochs + 1):
        pm.train()
        order = list(range(len(dpo_items)))
        rng.shuffle(order)
        opt_dpo.zero_grad()
        dpo_losses = []
        wins = 0
        for i, idx in enumerate(order, 1):
            c_ids, r_ids, plen, ref_c, ref_r, _ = dpo_items[idx]
            pol_c = sequence_response_logprob(pm, c_ids, plen, need_grad=True)
            pol_r = sequence_response_logprob(pm, r_ids, plen, need_grad=True)
            logits_diff = beta * ((pol_c - ref_c) - (pol_r - ref_r))
            loss = -F.logsigmoid(logits_diff) / float(grad_accum)
            if logits_diff.item() > 0:
                wins += 1
            dpo_losses.append(loss.item() * grad_accum)
            loss.backward()
            del pol_c, pol_r, logits_diff, loss
            if i % grad_accum == 0 or i == len(order):
                dpo_step += 1
                prog = dpo_step / max(1, total_dpo_steps)
                cur_lr = lr_dpo * 0.15 + lr_dpo * 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt_dpo.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt_dpo.step()
                opt_dpo.zero_grad()
        log(
            f"  DPO Epoch {ep}/{dpo_epochs} complete | elapsed={time.time()-t_dpo:.0f}s "
            f"| mean_loss={sum(dpo_losses)/max(1,len(dpo_losses)):.4f} | margin_acc={wins}/{len(dpo_items)}"
        )

    dpo_dir = APACHE_DIR / "adapter_dpo"
    pm.save_pretrained(dpo_dir)
    log(f"Saved clean-room DPO adapter -> {dpo_dir}")

    prov = {
        "license": "Apache-2.0",
        "provenance_lane": "apache-2.0-clean",
        "base_model": IT_REPO,
        "sft_examples": len(sft_rows),
        "sft_epochs": n_epochs,
        "dpo_pairs": len(dpo_pairs),
        "dpo_breakdown": dict(Counter(x["kind"] for x in dpo_pairs)),
        "noncommercial_editlens_rows": 0,
        "private_memoir_rows": 0,
        "url_and_code_placeholder_masked_training": True,
    }
    (APACHE_DIR / "training_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    # Free training graph before running quick held-out verification via GadsbyEngine
    del pm, base_model, opt, opt_dpo, tokenized_sft, tokenized_dpo, dpo_items
    free_gpu()

    log("Running held-out verification on 18 worst-offender sections + 4 no-harm controls via GadsbyEngine...")
    engine = GadsbyEngine(adapters_dir=APACHE_DIR, device="cuda")
    eval_slop = read_jsonl(V1_DIR / "eval_heldout_slop20.jsonl")
    eval_noharm = read_jsonl(V1_DIR / "eval_heldout_noharm4.jsonl")

    slop_out = []
    for idx, r in enumerate(eval_slop, 1):
        res = engine.rewrite_section(r["orig_markdown"], mode="auto", seed=20261228 + idx * 100)
        slop_out.append(res)
        if idx % 6 == 0 or idx == len(eval_slop):
            err_rem = sum(x["diag"]["deslopper_errors"] for x in slop_out)
            tot_rem = sum(x["diag"]["deslopper_total"] for x in slop_out)
            url_ok = sum(1 for x in slop_out if not x.get("missing_urls"))
            log(f"  [Apache-2.0 Eval {idx}/{len(eval_slop)}] urls_intact={url_ok}/{idx} | err_tells={err_rem} | total_tells={tot_rem}")

    nh_out = [engine.rewrite_section(r["orig_markdown"], mode="auto") for r in eval_noharm]
    summary = {
        "n_heldout": len(slop_out),
        "urls_intact": sum(1 for x in slop_out if not x.get("missing_urls")),
        "error_tells_remaining": sum(x["diag"]["deslopper_errors"] for x in slop_out),
        "total_tells_remaining": sum(x["diag"]["deslopper_total"] for x in slop_out),
        "trailing_ing_remaining": sum(x["diag"]["trailing_ing_count"] for x in slop_out),
        "mean_word_edit_pct": round(sum(x["word_edit_pct"] for x in slop_out) / len(slop_out), 1),
        "mean_nli_composite": round(sum(x["nli"]["composite"] for x in slop_out) / len(slop_out), 4),
        "noharm_mean_edit_pct": round(sum(x["word_edit_pct"] for x in nh_out) / len(nh_out), 1),
    }
    (APACHE_DIR / "heldout_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"CLEAN-ROOM APACHE-2.0 VERIFICATION SUMMARY: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
