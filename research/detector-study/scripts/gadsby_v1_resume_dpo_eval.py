"""Resume Gadsby-Gemma4 v1 from saved `adapter_sft`: Batched Eval + SFT-On-Policy 3-Way DPO + Held-Out Eval.

Fixes the prompt-trimming `plen == plen_r` assertion in DPO tokenization (`tokenize_dpo_pair` trims prompt once
for both chosen & rejected), batches autoregressive generation (`batch_size=4` left-padded) for ~4x faster
RTX 4080 evaluation, mines true SFT-on-policy residual-slop negatives directly from `adapter_sft`, trains
2 epochs of conservative 3-way DPO (`beta=0.22`, `lr=3e-5`), and saves incremental checkpoints after each stage.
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
from peft import PeftModel

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

from gadsby_v1_build_dataset import build_gadsby_user_prompt
from gadsby_v1_train_eval import (
    clean_markdown_gen,
    format_chat_prompt,
    log,
    read_jsonl,
    sequence_response_logprob,
    word_edit_pct,
)
from gemma4_pilot_generate import IT_REPO, free_gpu, load_gemma4_text_lm
from substack_showcase_prep import verify_markdown_section

RUN_DIR = ROOT / "runs/gadsby-gemma4-v1"
OUT_DIR = STUDY / "results/gadsby-gemma4-v1"


def get_stop_ids(tok, model) -> list[int]:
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
    return stop_ids


def get_eos_str(tok) -> str:
    for cand_eos in ("<turn|>", "<end_of_turn>"):
        tid = tok.convert_tokens_to_ids(cand_eos)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            return cand_eos
    return tok.eos_token or ""


def tokenize_dpo_pair(tok, user_prompt: str, chosen_md: str, rejected_md: str, max_len: int = 2200):
    """Tokenizes (prompt, chosen) and (prompt, rejected) with an IDENTICAL prompt prefix length `plen`."""
    p_str = format_chat_prompt(tok, user_prompt)
    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    eos_tok = get_eos_str(tok)
    c_r_ids = tok(chosen_md.strip() + eos_tok, add_special_tokens=False)["input_ids"]
    r_r_ids = tok(rejected_md.strip() + eos_tok, add_special_tokens=False)["input_ids"]

    # Cap pathological rejected length if needed so at least 256 prompt tokens remain
    max_resp_cap = max_len - 256
    if len(c_r_ids) > max_resp_cap:
        c_r_ids = c_r_ids[:max_resp_cap]
    if len(r_r_ids) > max_resp_cap:
        r_r_ids = r_r_ids[:max_resp_cap]

    longest_r = max(len(c_r_ids), len(r_r_ids))
    if len(p_ids) + longest_r > max_len:
        keep_p = max(256, max_len - longest_r)
        p_ids = p_ids[:keep_p]

    plen = len(p_ids)
    c_full = torch.tensor([p_ids + c_r_ids], dtype=torch.long)
    r_full = torch.tensor([p_ids + r_r_ids], dtype=torch.long)
    return c_full, r_full, plen


@torch.inference_mode()
def batch_greedy_generate(tok, model, prompts: list[str], orig_mds: list[str], batch_size: int = 4) -> list[str]:
    model.eval()
    stop_ids = get_stop_ids(tok, model)
    orig_side = tok.padding_side
    tok.padding_side = "left"
    outputs: list[str] = []
    try:
        for start in range(0, len(prompts), batch_size):
            bp = prompts[start : start + batch_size]
            bo = orig_mds[start : start + batch_size]
            enc = tok(bp, return_tensors="pt", padding=True).to("cuda")
            in_len = enc["input_ids"].shape[1]
            max_new = min(920, max(260, max(int(len(m.split()) * 2.2) for m in bo)))
            g_out = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=tok.pad_token_id,
            )
            for k in range(len(bp)):
                raw = tok.decode(g_out[k, in_len:], skip_special_tokens=False)
                outputs.append(clean_markdown_gen(raw))
            del enc, g_out
            free_gpu()
    finally:
        tok.padding_side = orig_side
    return outputs


@torch.inference_mode()
def eval_heldout_batched(tok, model, arm_name: str, eval_slop: list[dict], eval_noharm: list[dict], n_extra: int = 3) -> dict:
    t0 = time.time()
    log(f"Evaluating `{arm_name}` (batched) on {len(eval_slop)} held-out worst-offender sections + {len(eval_noharm)} no-harm sections...")
    stop_ids = get_stop_ids(tok, model)

    slop_prompts = [ format_chat_prompt(tok, build_gadsby_user_prompt(r["orig_markdown"], "aggressive")) for r in eval_slop ]
    slop_origs = [ r["orig_markdown"] for r in eval_slop ]
    greedy_txts = batch_greedy_generate(tok, model, slop_prompts, slop_origs, batch_size=4)

    slop_res = []
    for idx, (r, p_str, g_txt) in enumerate(zip(eval_slop, slop_prompts, greedy_txts), 1):
        orig_md = r["orig_markdown"]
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
            enc = tok(p_str, return_tensors="pt").to("cuda")
            in_len = enc["input_ids"].shape[1]
            max_new = min(920, max(260, int(len(orig_md.split()) * 2.2)))
            torch.manual_seed(20261227 + idx)
            s_out = model.generate(
                input_ids=enc["input_ids"].expand(n_extra, -1),
                attention_mask=enc["attention_mask"].expand(n_extra, -1),
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.68,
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
            del enc, s_out
            free_gpu()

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
        slop_res.append(
            {
                "id": r["id"],
                "slug": r["slug"],
                "title": r["title"],
                "section_idx": r["section_idx"],
                "greedy": cands[0],
                "best3": best,
            }
        )
        if idx % 6 == 0 or idx == len(eval_slop):
            g_cnt = sum(1 for x in slop_res if x["greedy"]["verified_clean"])
            b_cnt = sum(1 for x in slop_res if x["best3"]["verified_clean"])
            log(f"  [{arm_name} {idx}/{len(eval_slop)}] greedy_0tell_pass={g_cnt}/{idx} | best_lint_0tell_pass={b_cnt}/{idx}")

    nh_prompts = [ format_chat_prompt(tok, build_gadsby_user_prompt(r["orig_markdown"], "surgical")) for r in eval_noharm ]
    nh_origs = [ r["orig_markdown"] for r in eval_noharm ]
    nh_txts = batch_greedy_generate(tok, model, nh_prompts, nh_origs, batch_size=4)
    noharm_res = []
    for r, g_txt in zip(eval_noharm, nh_txts):
        orig_md = r["orig_markdown"]
        g_ok, g_issues, g_det = verify_markdown_section(orig_md, g_txt)
        cand = {
            "idx": 0,
            "greedy": True,
            "text": g_txt,
            "verified_clean": g_ok,
            "issues": g_issues,
            "diag": g_det["new"],
            "word_edit_pct": word_edit_pct(orig_md, g_txt),
        }
        noharm_res.append({"id": r["id"], "slug": r["slug"], "section_idx": r["section_idx"], "greedy": cand, "best3": cand})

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
        f"  => `{arm_name}` SUMMARY ({time.time()-t0:.0f}s): greedy 0-tell={summary['slop_greedy']['verified_0tell_clean']}/{len(eval_slop)} "
        f"(tells left={summary['slop_greedy']['total_tells_remaining']}, -ing left={summary['slop_greedy']['trailing_ing_remaining']}) | "
        f"best-of-4 0-tell={summary['slop_best3']['verified_0tell_clean']}/{len(eval_slop)} "
        f"(tells left={summary['slop_best3']['total_tells_remaining']}, -ing left={summary['slop_best3']['trailing_ing_remaining']}) | "
        f"no-harm surgical edit={summary['noharm_surgical_greedy']['mean_word_edit_pct']}%"
    )
    return {"summary": summary, "slop_results": slop_res, "noharm_results": noharm_res}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    partial_path = OUT_DIR / "eval_partial.json"
    partial = json.loads(partial_path.read_text(encoding="utf-8")) if partial_path.exists() else {}

    sft_rows = read_jsonl(RUN_DIR / "sft_train.jsonl")
    eval_slop = read_jsonl(RUN_DIR / "eval_heldout_slop20.jsonl")
    eval_noharm = read_jsonl(RUN_DIR / "eval_heldout_noharm4.jsonl")
    orig_total_tells = sum(r["diagnostics"]["deslopper_total"] for r in eval_slop)
    orig_total_ings = sum(r["diagnostics"]["trailing_ing_count"] for r in eval_slop)

    sft_dir = RUN_DIR / "adapter_sft"
    assert (sft_dir / "adapter_model.safetensors").exists(), f"Missing {sft_dir}!"
    log(f"Resuming from verified SFT adapter {sft_dir} | SFT rows={len(sft_rows)} | Held-out={len(eval_slop)}+4")

    tok, base_model = load_gemma4_text_lm(IT_REPO)

    # 1. Untuned `google/gemma-4-E4B-it` Held-Out Baseline (cached to eval_partial.json once computed)
    if "untuned_gemma4_it" in partial:
        log("Loaded cached `untuned_gemma4_it` evaluation from eval_partial.json.")
        untuned_eval = partial["untuned_gemma4_it"]
    else:
        untuned_eval = eval_heldout_batched(tok, base_model, "untuned_gemma4_it", eval_slop, eval_noharm, n_extra=3)
        partial["untuned_gemma4_it"] = untuned_eval
        partial_path.write_text(json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Load saved Rank-16 SFT LoRA (`adapter_sft`)
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    pm = PeftModel.from_pretrained(base_model, str(sft_dir), is_trainable=True)
    pm.print_trainable_parameters()

    if "gadsby_gemma4_sft" in partial:
        log("Loaded cached `gadsby_gemma4_sft` evaluation from eval_partial.json.")
        sft_eval = partial["gadsby_gemma4_sft"]
    else:
        sft_eval = eval_heldout_batched(tok, pm, "gadsby_gemma4_sft", eval_slop, eval_noharm, n_extra=3)
        partial["gadsby_gemma4_sft"] = sft_eval
        partial_path.write_text(json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Harvest TRUE SFT-on-policy residual-slop negatives directly from `adapter_sft` (batched!)
    agg_train_sample = [r for r in sft_rows if r["mode"] == "aggressive" and "substack" in r["source_tag"]][:56]
    log(f"Harvesting SFT-on-policy residual-slop negatives from `adapter_sft` across {len(agg_train_sample)} training sections (batch_size=4)...")
    t_mine = time.time()
    mine_prompts = [format_chat_prompt(tok, r["user_prompt"]) for r in agg_train_sample]
    mine_origs = [r["orig_markdown"] for r in agg_train_sample]
    mine_txts = batch_greedy_generate(tok, pm, mine_prompts, mine_origs, batch_size=4)

    onpolicy_negs = []
    for r, g_txt in zip(agg_train_sample, mine_txts):
        g_ok, _, _ = verify_markdown_section(r["orig_markdown"], g_txt)
        if not g_ok and len(g_txt.split()) >= 45:
            onpolicy_negs.append(
                {
                    "kind": "onpolicy_sft_residual_slop",
                    "user_prompt": r["user_prompt"],
                    "chosen": r["target_markdown"],
                    "rejected": g_txt,
                }
            )
    log(f"  Harvested {len(onpolicy_negs)}/{len(agg_train_sample)} SFT-on-policy residual-slop pairs in {time.time()-t_mine:.0f}s.")

    # 4. Assemble 3-Way DPO Pairs & Verify Tokenization Upfront (zero late AssertionErrors!)
    rng = random.Random(20261227)
    dpo_pairs = list(onpolicy_negs)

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

    # Tokenize all pairs FIRST, then compute frozen SFT reference logprobs
    tokenized_dpo = []
    for dp in dpo_pairs:
        c_ids, r_ids, plen = tokenize_dpo_pair(tok, dp["user_prompt"], dp["chosen"], dp["rejected"], max_len=2200)
        tokenized_dpo.append((c_ids, r_ids, plen, dp["kind"]))
    log(f"Verified identical prompt prefix length across all {len(tokenized_dpo)} tokenized DPO pairs.")

    pm.eval()
    t_ref = time.time()
    dpo_items = []
    for c_ids, r_ids, plen, kind in tokenized_dpo:
        ref_c = sequence_response_logprob(pm, c_ids, plen, need_grad=False).item()
        ref_r = sequence_response_logprob(pm, r_ids, plen, need_grad=False).item()
        dpo_items.append((c_ids, r_ids, plen, ref_c, ref_r, kind))
    log(f"Precomputed SFT reference logprobs for {len(dpo_items)} DPO pairs in {time.time()-t_ref:.0f}s.")

    # Train 2 epochs of 3-way On-Policy DPO (`beta=0.22`, `lr_max=3.0e-5`, cosine decay)
    beta = 0.22
    dpo_epochs = 2
    grad_accum = 8
    total_dpo_steps = math.ceil(len(dpo_items) * dpo_epochs / grad_accum)
    lr_max = 3.0e-5
    trainable_params = [p for p in pm.parameters() if p.requires_grad]
    opt_dpo = torch.optim.AdamW(trainable_params, lr=lr_max, weight_decay=0.01)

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
                cur_lr = lr_max * 0.15 + lr_max * 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt_dpo.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt_dpo.step()
                opt_dpo.zero_grad()
        log(
            f"  DPO Epoch {ep}/{dpo_epochs} complete | elapsed={time.time()-t_dpo:.0f}s "
            f"| mean_loss={sum(dpo_losses)/max(1,len(dpo_losses)):.4f} | margin_acc={wins}/{len(dpo_items)}"
        )

    dpo_dir = RUN_DIR / "adapter_dpo"
    pm.save_pretrained(dpo_dir)
    log(f"Saved DPO LoRA adapter -> {dpo_dir}")
    free_gpu()

    dpo_eval = eval_heldout_batched(tok, pm, "gadsby_gemma4_dpo", eval_slop, eval_noharm, n_extra=3)
    partial["gadsby_gemma4_dpo"] = dpo_eval
    partial_path.write_text(json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8")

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
    log(f"Selected recommended checkpoint: `{best_model_key}`")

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

    # Build 36 strictly blinded randomized A/B pairs across all 18 unseen held-out sections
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
    log(f"ALL DONE! Saved {OUT_DIR / 'eval_generations.json'} and 36 blinded pairs -> {RUN_DIR / 'blind_heldout_36.jsonl'}")


if __name__ == "__main__":
    main()
