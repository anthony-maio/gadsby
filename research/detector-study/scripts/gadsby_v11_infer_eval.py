"""Run Gadsby-Gemma4 v1.1 Inference & Held-Out Evaluation on Local RTX 4080 (Zero Retraining).

Upgrades over v1:
  1. Lossless `https://u.gadsby/k` URL & `[[CODE_BLOCK_k]]` Fenced-Code Masking + Dynamic `max_new_tokens` (up to 1,750).
  2. Structure-Aware Two-Adapter Auto-Router (`passthrough` | `structural_aggressive` | `cohesive_surgical`)
     combining `adapter_sft` (minimal-touch surgical precision) and `adapter_dpo` (structural template dissolution),
     with paragraph-group chunking (~220w) on non-template long investigative essays.
  3. Paragraph-Window Bidirectional DeBERTa-v3 NLI + Numeric/Acronym Anchor Candidate Selection.

Outputs:
  - `results/gadsby-gemma4-v1/eval_v11_generations.json`
  - `runs/gadsby-gemma4-v1/blind_v11_heldout_36.jsonl` + `blind_v11_heldout_key.json`
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

from gadsby_v1_build_dataset import build_gadsby_user_prompt
from gadsby_v1_resume_dpo_eval import get_stop_ids
from gadsby_v1_train_eval import clean_markdown_gen, format_chat_prompt, log, read_jsonl, word_edit_pct
from gadsby_v11_utils import (
    DebertaNliValidator,
    classify_section_route,
    count_ascii_emdashes,
    has_bold_bullet_wall,
    has_structural_template,
    mask_markdown,
    reattach_verbatim_anchor_links,
    split_cohesive_chunks,
    unmask_markdown,
)
from gemma4_pilot_generate import IT_REPO, free_gpu, load_gemma4_text_lm
from substack_showcase_prep import LINK_URL_RE, lint_md_detailed, verify_markdown_section

RUN_DIR = ROOT / "runs/gadsby-gemma4-v1"
OUT_DIR = STUDY / "results/gadsby-gemma4-v1"


def build_v11_prompt(masked_md: str, mode: str) -> str:
    base_p = build_gadsby_user_prompt(masked_md, mode)
    n_dashes = count_ascii_emdashes(masked_md)
    if n_dashes > 0:
        base_p = base_p.replace(
            "\n\nDraft Markdown:\n",
            f"\nFlagged ASCII Double-Hyphen Dashes (` -- ` to replace with clean punctuation): {n_dashes}\n\nDraft Markdown:\n",
            1,
        )
    return base_p


@torch.inference_mode()
def generate_adapter_candidates(
    tok,
    pm: PeftModel,
    adapter_name: str,
    user_prompt: str,
    masked_orig: str,
    n_sampled: int = 0,
    temp: float = 0.65,
    seed: int = 20261228,
) -> list[dict]:
    pm.set_adapter(adapter_name)
    pm.eval()
    stop_ids = get_stop_ids(tok, pm)
    p_str = format_chat_prompt(tok, user_prompt)
    enc = tok(p_str, return_tensors="pt").to("cuda")
    in_len = enc["input_ids"].shape[1]

    # Dynamic token cap: never truncate long multi-paragraph sections at 920 tokens!
    max_new = min(1750, max(320, int(len(masked_orig.split()) * 2.45) + 200))

    out_cands = []
    g_out = pm.generate(
        **enc,
        max_new_tokens=max_new,
        do_sample=False,
        eos_token_id=stop_ids,
        pad_token_id=tok.pad_token_id,
    )
    g_txt = clean_markdown_gen(tok.decode(g_out[0, in_len:], skip_special_tokens=False))
    out_cands.append({"adapter": adapter_name, "greedy": True, "masked_text": g_txt})
    del g_out
    free_gpu()

    if n_sampled > 0:
        torch.manual_seed(seed)
        s_out = pm.generate(
            input_ids=enc["input_ids"].expand(n_sampled, -1),
            attention_mask=enc["attention_mask"].expand(n_sampled, -1),
            max_new_tokens=max_new,
            do_sample=True,
            temperature=temp,
            top_p=0.92,
            eos_token_id=stop_ids,
            pad_token_id=tok.pad_token_id,
        )
        for k in range(n_sampled):
            stxt = clean_markdown_gen(tok.decode(s_out[k, in_len:], skip_special_tokens=False))
            out_cands.append({"adapter": adapter_name, "greedy": False, "masked_text": stxt})
        del s_out
        free_gpu()

    del enc
    return out_cands


def looks_truncated(md_text: str) -> bool:
    s = md_text.strip()
    if not s:
        return True
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    while lines and lines[-1] in ("---", "***", "___"):
        lines.pop()
    if not lines:
        return True
    last_line = lines[-1]
    if last_line.startswith("#"):
        return False
    # Check unbalanced brackets/parens on last line
    if last_line.count("(") != last_line.count(")") or last_line.count("[") != last_line.count("]"):
        return True
    # Complete standalone Markdown citation line e.g. `[OpenAI: ...](https://...)`
    if re.fullmatch(r"[-*]?\s*\*?\[[^\]]+\]\(https?://[^)\s]+\)\*?\.?", last_line):
        return False
    tail = re.sub(r"[*_`)\]\"]+$", "", last_line).strip()
    if not tail:
        return True
    return tail[-1] not in ".!?:"


def score_full_or_chunk_candidate(
    orig_unmasked: str,
    cand_unmasked: str,
    expected_urls: set[str],
    route: str,
    nli: DebertaNliValidator,
) -> dict:
    ok, issues, det = verify_markdown_section(orig_unmasked, cand_unmasked)
    d_new = det["new"]
    present_urls = set(LINK_URL_RE.findall(cand_unmasked))
    missing_urls = sorted(expected_urls - present_urls)
    trunc = looks_truncated(cand_unmasked)
    leftover_tmpl = 1 if has_structural_template(cand_unmasked) else 0
    leftover_bbul = 1 if has_bold_bullet_wall(cand_unmasked) else 0
    leftover_ascii_dash = count_ascii_emdashes(cand_unmasked)
    w_edit = word_edit_pct(orig_unmasked, cand_unmasked)
    nli_sc = nli.score_pair(orig_unmasked, cand_unmasked)

    # Fidelity gate: must keep all URLs, not truncate, avoid high NLI contradiction, and retain required paragraphs
    fidelity_ok = (
        len(missing_urls) == 0
        and not trunc
        and nli_sc["max_contra"] < 0.55
        and nli_sc["fwd_min"] >= 0.30
        and nli_sc["anchor_recall"] >= 0.80
    )

    slop_burden = (
        d_new["deslopper_errors"] * 4
        + d_new["deslopper_warns"]
        + d_new["trailing_ing_count"] * 2
        + leftover_ascii_dash
    )

    if route == "structural_aggressive":
        # Must dissolve template labels / bold-bullet walls while preserving factual fidelity!
        struct_leftover = leftover_tmpl * 6 + leftover_bbul * 4 + (3 if w_edit < 18.0 else 0)
        rank_key = (
            0 if len(missing_urls) == 0 else 1,
            0 if not trunc else 1,
            0 if fidelity_ok else 1,
            struct_leftover + slop_burden,
            -round(nli_sc["composite"], 2),
        )
    else:
        # Cohesive surgical chunk: eliminate localized tells without runaway rewriting (>50% edit)
        over_edit_pen = 1 if w_edit > 52.0 else 0
        rank_key = (
            0 if len(missing_urls) == 0 else 1,
            0 if not trunc else 1,
            0 if fidelity_ok else 1,
            over_edit_pen,
            slop_burden,
            -round(nli_sc["composite"], 2),
        )

    return {
        "text": cand_unmasked,
        "verified_clean": ok and len(missing_urls) == 0 and not trunc,
        "issues": issues,
        "diag": d_new,
        "word_edit_pct": w_edit,
        "missing_urls": missing_urls,
        "truncated": trunc,
        "leftover_template": bool(leftover_tmpl),
        "leftover_bold_bullets": bool(leftover_bbul),
        "leftover_ascii_emdashes": leftover_ascii_dash,
        "nli": nli_sc,
        "fidelity_ok": fidelity_ok,
        "rank_key": rank_key,
    }


def rewrite_section_v11(tok, pm: PeftModel, nli: DebertaNliValidator, orig_md: str, sec_seed: int) -> dict:
    masked_md, tok_to_url, code_map = mask_markdown(orig_md)
    rt = classify_section_route(masked_md)
    route = rt["route"]

    if route == "passthrough":
        ok, issues, det = verify_markdown_section(orig_md, orig_md)
        nli_sc = {"fwd_mean": 1.0, "fwd_min": 1.0, "rev_mean": 1.0, "max_contra": 0.0, "anchor_recall": 1.0, "composite": 1.0}
        cand = {
            "idx": 0,
            "adapter": "passthrough",
            "route": route,
            "greedy": True,
            "text": orig_md,
            "verified_clean": ok,
            "issues": issues,
            "diag": det["new"],
            "word_edit_pct": 0.0,
            "nli": nli_sc,
        }
        return {"greedy": cand, "best": cand, "route": route, "n_chunks": 1}

    if route == "structural_aggressive":
        up = build_v11_prompt(masked_md, "aggressive")
        expected_urls = set(LINK_URL_RE.findall(orig_md))
        scored = []

        def _add_raw(raw_list):
            for rc in raw_list:
                unmasked = reattach_verbatim_anchor_links(orig_md, unmask_markdown(rc["masked_text"], tok_to_url, code_map))
                sc = score_full_or_chunk_candidate(orig_md, unmasked, expected_urls, route, nli)
                sc.update({"idx": len(scored), "adapter": rc["adapter"], "route": route, "greedy": rc["greedy"]})
                scored.append(sc)

        # 1. DPO greedy first; only sample 2 extra DPO candidates if greedy wasn't already 0-tell + fidelity_ok + dissolved
        _add_raw(generate_adapter_candidates(tok, pm, "dpo", up, masked_md, n_sampled=0))
        g0 = scored[0]
        if not (
            g0["verified_clean"]
            and g0["fidelity_ok"]
            and not g0["leftover_template"]
            and not g0["leftover_bold_bullets"]
            and g0["leftover_ascii_emdashes"] == 0
        ):
            p_str = format_chat_prompt(tok, up)
            enc = tok(p_str, return_tensors="pt").to("cuda")
            in_len = enc["input_ids"].shape[1]
            max_new = min(1750, max(320, int(len(masked_md.split()) * 2.45) + 200))
            pm.set_adapter("dpo")
            pm.eval()
            torch.manual_seed(sec_seed)
            s_out = pm.generate(
                input_ids=enc["input_ids"].expand(2, -1),
                attention_mask=enc["attention_mask"].expand(2, -1),
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.66,
                top_p=0.92,
                eos_token_id=get_stop_ids(tok, pm),
                pad_token_id=tok.pad_token_id,
            )
            _add_raw(
                [
                    {"adapter": "dpo", "greedy": False, "masked_text": clean_markdown_gen(tok.decode(s_out[k, in_len:], skip_special_tokens=False))}
                    for k in range(2)
                ]
            )
            del enc, s_out
            free_gpu()

        # 2. Only invoke SFT fallback if no DPO candidate passed fidelity_ok + dissolved structure cleanly
        has_strong_dpo = any(
            c["fidelity_ok"] and not c["leftover_template"] and not c["leftover_bold_bullets"] for c in scored
        )
        if not has_strong_dpo:
            _add_raw(generate_adapter_candidates(tok, pm, "sft", up, masked_md, n_sampled=0))

        best = min(scored, key=lambda c: (c["rank_key"], 0 if c["greedy"] else 1))
        greedy_dpo = scored[0]
        for c in scored:
            c.pop("rank_key", None)
        return {"greedy": greedy_dpo, "best": best, "route": route, "n_chunks": 1}

    # `cohesive_surgical`: split into cohesive ~220-word paragraph groups so clean paragraphs stay 100% untouched!
    masked_chunks = split_cohesive_chunks(masked_md, target_max_words=230)
    rebuilt_greedy_chunks = []
    rebuilt_best_chunks = []
    adapters_used = []

    for c_idx, m_chunk in enumerate(masked_chunks):
        c_diag = lint_md_detailed(m_chunk)
        c_dashes = count_ascii_emdashes(m_chunk)
        orig_chunk_unmasked = unmask_markdown(m_chunk, tok_to_url, code_map)

        if c_diag["deslopper_total"] == 0 and c_diag["trailing_ing_count"] == 0 and c_dashes == 0:
            rebuilt_greedy_chunks.append(orig_chunk_unmasked)
            rebuilt_best_chunks.append(orig_chunk_unmasked)
            adapters_used.append("passthrough_chunk")
            continue

        up_surg = build_v11_prompt(m_chunk, "surgical")
        exp_chunk_urls = set(LINK_URL_RE.findall(orig_chunk_unmasked))
        scored_c = []

        def _eval_raw(raw_list):
            for rc in raw_list:
                unmasked_c = reattach_verbatim_anchor_links(orig_chunk_unmasked, unmask_markdown(rc["masked_text"], tok_to_url, code_map))
                sc = score_full_or_chunk_candidate(orig_chunk_unmasked, unmasked_c, exp_chunk_urls, route, nli)
                sc.update({"idx": len(scored_c), "adapter": rc["adapter"], "greedy": rc["greedy"]})
                scored_c.append(sc)

        # 1. Try SFT surgical greedy + DPO surgical greedy first
        _eval_raw(generate_adapter_candidates(tok, pm, "sft", up_surg, m_chunk, n_sampled=0))
        _eval_raw(generate_adapter_candidates(tok, pm, "dpo", up_surg, m_chunk, n_sampled=1, temp=0.52, seed=sec_seed + c_idx * 31))

        # 2. Only run SFT aggressive fallback if no candidate yet is zero-tell + fidelity_ok
        if not any(c["verified_clean"] and c["fidelity_ok"] and c["leftover_ascii_emdashes"] == 0 for c in scored_c):
            up_agg = build_v11_prompt(m_chunk, "aggressive")
            _eval_raw(generate_adapter_candidates(tok, pm, "sft", up_agg, m_chunk, n_sampled=0))

        best_c = min(scored_c, key=lambda c: (c["rank_key"], 0 if c["greedy"] else 1))
        rebuilt_greedy_chunks.append(scored_c[0]["text"])
        # Safety net: if even best_c dropped a URL or truncated, preserve original chunk so we NEVER lose citations!
        if best_c["missing_urls"] or best_c["truncated"]:
            rebuilt_best_chunks.append(orig_chunk_unmasked)
            adapters_used.append("fallback_orig_chunk")
        else:
            rebuilt_best_chunks.append(best_c["text"])
            adapters_used.append(best_c["adapter"])

    full_greedy = "\n\n".join(rebuilt_greedy_chunks)
    full_best = "\n\n".join(rebuilt_best_chunks)
    exp_all_urls = set(LINK_URL_RE.findall(orig_md))
    g_sc = score_full_or_chunk_candidate(orig_md, full_greedy, exp_all_urls, route, nli)
    b_sc = score_full_or_chunk_candidate(orig_md, full_best, exp_all_urls, route, nli)
    g_sc.pop("rank_key", None)
    b_sc.pop("rank_key", None)
    g_sc.update({"idx": 0, "adapter": "sft_chunk_greedy", "route": route, "greedy": True})
    b_sc.update({"idx": 1, "adapter": "+".join(adapters_used), "route": route, "greedy": False})
    return {"greedy": g_sc, "best": b_sc, "route": route, "n_chunks": len(masked_chunks)}


def agg_metrics(items: list[dict], key: str) -> dict:
    n = len(items)
    cs = [x[key] for x in items]
    return {
        "n": n,
        "verified_0tell_clean": sum(1 for c in cs if c["verified_clean"]),
        "zero_missing_urls": sum(1 for c in cs if not any(i.startswith("missing_urls") for i in c["issues"])),
        "total_tells_remaining": sum(c["diag"]["deslopper_total"] for c in cs),
        "error_tells_remaining": sum(c["diag"]["deslopper_errors"] for c in cs),
        "warn_tells_remaining": sum(c["diag"]["deslopper_warns"] for c in cs),
        "trailing_ing_remaining": sum(c["diag"]["trailing_ing_count"] for c in cs),
        "mean_word_edit_pct": round(sum(c["word_edit_pct"] for c in cs) / max(1, n), 1),
        "mean_avg_word_len": round(sum(c["diag"]["avg_word_len"] for c in cs) / max(1, n), 3),
        "mean_nli_composite": round(sum(c["nli"]["composite"] for c in cs) / max(1, n), 4),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    partial_p = OUT_DIR / "eval_v11_partial.json"
    done_slop: dict[str, dict] = {}
    if partial_p.exists():
        prev = json.loads(partial_p.read_text(encoding="utf-8"))
        done_slop = {x["id"]: x for x in prev.get("slop_results", [])}

    eval_slop = read_jsonl(RUN_DIR / "eval_heldout_slop20.jsonl")
    eval_noharm = read_jsonl(RUN_DIR / "eval_heldout_noharm4.jsonl")
    v1_ev = json.loads((OUT_DIR / "eval_generations.json").read_text(encoding="utf-8"))

    log("Loading google/gemma-4-E4B-it + Dual Adapters (`adapter_sft` & `adapter_dpo`) + DeBERTa-v3 NLI...")
    tok, base_model = load_gemma4_text_lm(IT_REPO)
    pm = PeftModel.from_pretrained(base_model, str(RUN_DIR / "adapter_sft"), adapter_name="sft")
    pm.load_adapter(str(RUN_DIR / "adapter_dpo"), adapter_name="dpo")
    nli = DebertaNliValidator(device="cuda")
    log(f"Loaded dual-adapter Gemma-4 + DeBERTa-v3 NLI | Total GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    slop_res = []
    t0 = time.time()
    for idx, r in enumerate(eval_slop, 1):
        sid = r["id"]
        if sid in done_slop:
            res = done_slop[sid]
            slop_res.append(res)
            log(f"  [{idx}/{len(eval_slop)}] Cached {sid} | route={res['route']} | clean={res['best3']['verified_clean']}")
            continue

        t_s = time.time()
        out = rewrite_section_v11(tok, pm, nli, r["orig_markdown"], sec_seed=20261228 + idx * 100)
        rec = {
            "id": sid,
            "slug": r["slug"],
            "title": r["title"],
            "section_idx": r["section_idx"],
            "route": out["route"],
            "n_chunks": out["n_chunks"],
            "greedy": out["greedy"],
            "best3": out["best"],
        }
        slop_res.append(rec)
        partial_p.write_text(json.dumps({"slop_results": slop_res}, indent=2, ensure_ascii=False), encoding="utf-8")
        b = rec["best3"]
        log(
            f"  [{idx:02d}/{len(eval_slop)}] {sid:33s} ({time.time()-t_s:4.1f}s) | route={rec['route']:21s} (ch={rec['n_chunks']}) "
            f"| clean={str(b['verified_clean']):5s} | tells={b['diag']['deslopper_total']} ing={b['diag']['trailing_ing_count']} "
            f"| edit={b['word_edit_pct']:4.1f}% | NLI={b['nli']['composite']:.3f} | urls_miss={len(b.get('missing_urls', []))}"
        )

    noharm_res = []
    for idx, r in enumerate(eval_noharm, 1):
        out = rewrite_section_v11(tok, pm, nli, r["orig_markdown"], sec_seed=20269900 + idx)
        noharm_res.append(
            {
                "id": r["id"],
                "slug": r["slug"],
                "section_idx": r["section_idx"],
                "route": out["route"],
                "greedy": out["greedy"],
                "best3": out["best"],
            }
        )

    summary = {
        "slop_greedy": agg_metrics(slop_res, "greedy"),
        "slop_best3": agg_metrics(slop_res, "best3"),
        "noharm_surgical_greedy": agg_metrics(noharm_res, "best3"),
    }
    log(
        f"=> `gadsby_gemma4_v11` SUMMARY ({time.time()-t0:.0f}s): "
        f"best 0-tell={summary['slop_best3']['verified_0tell_clean']}/{len(eval_slop)} | "
        f"URLs preserved={summary['slop_best3']['zero_missing_urls']}/{len(eval_slop)} | "
        f"tells left={summary['slop_best3']['total_tells_remaining']} (err={summary['slop_best3']['error_tells_remaining']}) | "
        f"-ing left={summary['slop_best3']['trailing_ing_remaining']} | "
        f"mean NLI={summary['slop_best3']['mean_nli_composite']:.3f} | "
        f"no-harm edit={summary['noharm_surgical_greedy']['mean_word_edit_pct']}%"
    )

    v11_payload = {"summary": summary, "slop_results": slop_res, "noharm_results": noharm_res}
    (OUT_DIR / "eval_v11_generations.json").write_text(json.dumps(v11_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build strictly blinded 36-pair audit (18 vs Original + 18 vs Untuned `google/gemma-4-E4B-it`)
    rng = random.Random(20261228)
    untuned_by_id = {x["id"]: x["best3"]["text"] for x in v1_ev["arms"]["untuned_gemma4_it"]["slop_results"]}
    v11_by_id = {x["id"]: x["best3"]["text"] for x in slop_res}

    raw_blind = []
    for r in eval_slop:
        sid = r["id"]
        raw_blind.append((sid, r["slug"], "gadsby_vs_original", r["orig_markdown"], v11_by_id[sid]))
        raw_blind.append((sid, r["slug"], "gadsby_vs_untuned_it", untuned_by_id[sid], v11_by_id[sid]))

    rng.shuffle(raw_blind)
    blind_rows = []
    bkey = {}
    for idx, (sid, slug, cmp_kind, baseline_txt, gadsby_txt) in enumerate(raw_blind, 1):
        pid = f"v11pair_{idx:02d}"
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

    with (RUN_DIR / "blind_v11_heldout_36.jsonl").open("w", encoding="utf-8") as f:
        for row in blind_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (RUN_DIR / "blind_v11_heldout_key.json").write_text(json.dumps(bkey, indent=2), encoding="utf-8")
    log(f"Saved {OUT_DIR / 'eval_v11_generations.json'} and 36 blinded v1.1 pairs -> {RUN_DIR / 'blind_v11_heldout_36.jsonl'}")


if __name__ == "__main__":
    main()
