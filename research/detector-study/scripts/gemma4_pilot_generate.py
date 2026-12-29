"""Head-to-Head Gemma-4-E4B Generation on the 15 Frozen Pilot Passages.

Tests three arms using strictly high-craft, zero-slop authentic human few-shot pairs
(`highcraft_fewshot_top20.jsonl`, where every target has 0 deslopper tells, 0 trailing -ing
clauses, 0 elementary crutches, and equal/higher word length & lexical richness than AI):

  1. `gemma4_it`:     `google/gemma-4-E4B-it` (Instruct) with 4 multi-turn high-craft
                      diagnostic-conditioned few-shot examples (1 greedy + 7 sampled).
  2. `gemma4_base`:   `google/gemma-4-E4B` (Pretrained Base, zero RLHF) with 5 high-craft
                      diagnostic-conditioned few-shot examples (1 greedy + 7 sampled).
  3. `gemma4_hybrid`: Gemini `Deslopper Surgical` macro-edit recast through `google/gemma-4-E4B`
                      (Pretrained Base) conditioned on the same 5 high-craft pairs (1 greedy + 5 sampled).

Works identically on Colab (A100/L4) or locally on WSL RTX 4080 (loads text-only
`Gemma4ForCausalLM` in BF16 when VRAM < 22 GB so vision/audio towers are skipped).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Gemma4ForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prose_hygiene
from slop_diagnostics import analyze_passage, check_craft_guardrail

BASE_REPO = "google/gemma-4-E4B"
IT_REPO = "google/gemma-4-E4B-it"


def log(msg: str):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def read_jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def compact_diag(diag: dict) -> str:
    parts = []
    if diag.get("deslopper_hits"):
        tells = ", ".join(f"{h['name']}({h['matched']!r})" for h in diag["deslopper_hits"][:6])
        parts.append(f"tells=[{tells}]")
    if diag.get("trailing_ing_examples"):
        ings = "; ".join(repr(x[:42]) for x in diag["trailing_ing_examples"][:3])
        parts.append(f"trailing_ing=[{ings}]")
    if diag.get("syntactic_flags"):
        sfs = "; ".join(sf.split("(")[0].strip() for sf in diag["syntactic_flags"])
        parts.append(f"syntax=[{sfs}]")
    return " | ".join(parts) if parts else "polish rhythm & active voice; preserve full lexical register"


def select_fewshots(all_fs: list[dict], genre: str, k: int = 5) -> list[dict]:
    same = [x for x in all_fs if x["source"] == genre]
    other = [x for x in all_fs if x["source"] != genre]
    # Place cross-genre exemplars first and end with same-genre exemplars closest to target
    need_other = max(0, k - len(same))
    if len(same) >= k:
        chosen = same[:k]
    else:
        chosen = other[:need_other] + same
    return chosen[-k:]


def clean_output(raw: str) -> str:
    # Strip any thinking blocks if emitted by Gemma 4 -it
    t = re.sub(r"<\|?thought\|?>.*?</\|?thought\|?>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    if "<|thought|>" in t and "<|end_thought|>" in t:
        t = t.split("<|end_thought|>", 1)[-1]
    t = t.strip()
    # Stop at few-shot boundary markers or blank-line continuations
    for stop in ("\n###", "\nGenre:", "\nAI Draft:", "\nDiagnostics:", "\nHuman Original:", "\n\n"):
        if stop in t:
            t = t.split(stop, 1)[0].strip()
    # Strip leading quotes or labels if model echoed them
    t = re.sub(r"^(?:Human Original|Revision|Rewrite)\s*:\s*", "", t, flags=re.IGNORECASE).strip()
    t = " ".join(t.split())
    return t


class _CpuPLEWrapper(torch.nn.Module):
    """Keeps the 5.64 GB sparse 262K per-layer embedding lookup table in CPU RAM on 16GB GPUs."""

    def __init__(self, ple_module: torch.nn.Module):
        super().__init__()
        self.ple = ple_module.cpu()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.ple(input_ids.cpu()).to(device=input_ids.device, non_blocking=True)


def load_gemma4_text_lm(repo: str):
    if not os.environ.get("HF_TOKEN"):
        for tp in (Path.home() / ".cache/huggingface/token", Path("/mnt/c/Users/Ant/.cache/huggingface/token")):
            if tp.exists():
                os.environ["HF_TOKEN"] = tp.read_text(encoding="utf-8").strip()
                break
    log(f"Downloading / resolving tokenizer, config, and weights for {repo}...")
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    cfg = AutoConfig.from_pretrained(repo)
    text_cfg = getattr(cfg, "text_config", cfg)

    sf_path = hf_hub_download(repo_id=repo, filename="model.safetensors")
    log(f"Direct-streaming text-only Gemma4ForCausalLM ({repo}) onto GPU + CPU PLE...")
    t0 = time.time()
    with torch.device("meta"):
        model = Gemma4ForCausalLM(text_cfg)

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    offload_ple = total_vram_gb < 22.0 and hasattr(model.model, "embed_tokens_per_layer")

    expected_keys = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    sd = {}
    with safe_open(sf_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.language_model."):
                new_k = "model." + k[len("model.language_model.") :]
            elif k.startswith("model.") and not k.startswith(("model.vision_tower", "model.audio_tower", "model.embed_vision", "model.embed_audio")):
                new_k = k
            else:
                continue
            if new_k not in expected_keys:
                continue
            target_dev = "cpu" if (offload_ple and "embed_tokens_per_layer" in new_k) else "cuda"
            sd[new_k] = f.get_tensor(k).to(dtype=torch.bfloat16, device=target_dev)

    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    non_head_missing = [m for m in missing if m != "lm_head.weight"]
    if non_head_missing:
        raise RuntimeError(f"Missing weights loading {repo}: missing={non_head_missing[:8]}")
    del sd
    model.lm_head.weight = model.model.embed_tokens.weight
    model.model.embed_tokens.embed_scale = torch.tensor(
        text_cfg.hidden_size ** 0.5, dtype=torch.bfloat16, device="cuda"
    )
    if hasattr(model.model, "embed_tokens_per_layer"):
        ple_dev = "cpu" if offload_ple else "cuda"
        model.model.embed_tokens_per_layer.embed_scale = torch.tensor(
            text_cfg.hidden_size_per_layer_input ** 0.5, dtype=torch.bfloat16, device=ple_dev
        )
    rot_cls = type(model.model.rotary_emb)
    try:
        model.model.rotary_emb = rot_cls(text_cfg, device="cuda")
    except TypeError:
        model.model.rotary_emb = rot_cls(text_cfg).to("cuda")
    if offload_ple:
        model.model.embed_tokens_per_layer = _CpuPLEWrapper(model.model.embed_tokens_per_layer)
    model.eval()
    free_gpu()
    log(f"Loaded {repo} in {time.time()-t0:.1f}s | GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    return tok, model


def build_base_prompt(fewshots: list[dict], target_genre: str, target_text: str, target_diag: dict) -> str:
    blocks = [
        "### High-Craft Editorial Revisions (Preserve every factual claim, entity, number, and adult vocabulary register; eliminate AI clichés and trailing -ing participles)"
    ]
    for fs in fewshots:
        blocks.append(
            f"Genre: {fs['source']}\n"
            f"AI Draft: {fs['ai_text']}\n"
            f"Slop Cues: {compact_diag(fs['ai_diagnostics'])}\n"
            f"Human Original: {fs['human_text']}"
        )
    blocks.append(
        f"Genre: {target_genre}\n"
        f"AI Draft: {target_text}\n"
        f"Slop Cues: {compact_diag(target_diag)}\n"
        f"Human Original:"
    )
    return "\n\n".join(blocks) + " "


def build_it_prompt(tok, fewshots: list[dict], target_genre: str, target_text: str, target_diag: dict) -> str:
    sys_msg = (
        "You are a skilled human writer and editor. Revise the AI Draft into natural, vivid, pre-2022 adult human prose "
        "in the specified genre. Preserve 100% of factual claims, names, numbers, and nuances. Eliminate all flagged AI "
        "clichés and trailing -ing participial tack-ons, vary sentence openings and rhythm, and NEVER dumb down vocabulary "
        "or drop the reading level. Output ONLY the revised single paragraph."
    )
    msgs = []
    for idx, fs in enumerate(fewshots[-4:]):
        prefix = (sys_msg + "\n\n") if idx == 0 else ""
        msgs.append(
            {
                "role": "user",
                "content": f"{prefix}Genre: {fs['source']}\nSlop Cues: {compact_diag(fs['ai_diagnostics'])}\nAI Draft:\n{fs['ai_text']}",
            }
        )
        msgs.append({"role": "assistant", "content": fs["human_text"]})
    msgs.append(
        {
            "role": "user",
            "content": f"Genre: {target_genre}\nSlop Cues: {compact_diag(target_diag)}\nAI Draft:\n{target_text}",
        }
    )
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def generate_candidates(tok, model, prompt: str, n_sampled: int, temp: float = 0.78) -> list[tuple[int, bool, str]]:
    enc = tok(prompt, return_tensors="pt").to("cuda")
    in_len = enc["input_ids"].shape[1]

    stop_ids = [tok.eos_token_id]
    for tok_name in ("<end_of_turn>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(tok_name)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in stop_ids:
            stop_ids.append(tid)

    out = []
    # 1. Greedy single-shot
    g_ids = model.generate(
        **enc,
        max_new_tokens=240,
        do_sample=False,
        eos_token_id=stop_ids,
        pad_token_id=tok.pad_token_id,
    )
    g_txt = clean_output(tok.decode(g_ids[0, in_len:], skip_special_tokens=True))
    out.append((0, True, g_txt))

    # 2. Sampled batch
    if n_sampled > 0:
        torch.manual_seed(20261227)
        s_ids = model.generate(
            input_ids=enc["input_ids"].expand(n_sampled, -1),
            attention_mask=enc["attention_mask"].expand(n_sampled, -1),
            max_new_tokens=240,
            do_sample=True,
            temperature=temp,
            top_p=0.92,
            repetition_penalty=1.03,
            eos_token_id=stop_ids,
            pad_token_id=tok.pad_token_id,
        )
        for k in range(n_sampled):
            s_txt = clean_output(tok.decode(s_ids[k, in_len:], skip_special_tokens=True))
            out.append((k + 1, False, s_txt))
    return out


def record_candidates(arm: str, item: dict, orig_for_guardrail: str, gens: list[tuple[int, bool, str]]) -> list[dict]:
    rows = []
    for cand_idx, is_greedy, txt in gens:
        hyg = prose_hygiene.check_hygiene(orig_for_guardrail, txt)
        ok_craft, craft_reasons, craft_cmp = (False, ["empty"], {})
        wed = 0.0
        if txt:
            ok_craft, craft_reasons, craft_cmp = check_craft_guardrail(orig_for_guardrail, txt)
            wed = round(100.0 * word_edit_distance_ratio(orig_for_guardrail, txt), 1)
        valid_edit = 12.0 <= wed <= 78.0
        rows.append(
            {
                "id": item["id"],
                "source": item["source"],
                "arm": arm,
                "cand_idx": cand_idx,
                "greedy": is_greedy,
                "text": txt,
                "word_edit_pct": wed,
                "valid_edit": valid_edit,
                "hygiene_pass": len(hyg) == 0,
                "hygiene_fails": hyg,
                "craft_guardrail_pass": ok_craft,
                "craft_guardrail_reasons": craft_reasons,
                "craft_comparison": craft_cmp,
                "local_clean": bool(txt and valid_edit and len(hyg) == 0 and ok_craft),
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--fewshot", type=Path, required=True)
    ap.add_argument("--surgical-revs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pilot = read_jsonl(args.pilot)
    fewshots = read_jsonl(args.fewshot)
    surg_map = {r["id"]: r["surgical"] for r in read_jsonl(args.surgical_revs)}

    all_rows = []

    # --- PHASE 1: Pretrained BASE (`google/gemma-4-E4B`) for `gemma4_base` + `gemma4_hybrid` ---
    tok_b, mod_b = load_gemma4_text_lm(BASE_REPO)
    for idx, item in enumerate(pilot, 1):
        fs = select_fewshots(fewshots, item["source"], k=5)
        p_base = build_base_prompt(fs, item["source"], item["text"], item["diagnostics"])
        gens_b = generate_candidates(tok_b, mod_b, p_base, n_sampled=7, temp=0.78)
        rb = record_candidates("gemma4_base", item, item["text"], gens_b)
        all_rows.extend(rb)

        surg_txt = surg_map[item["id"]]
        p_hyb = build_base_prompt(fs, item["source"], surg_txt, analyze_passage(surg_txt))
        gens_h = generate_candidates(tok_b, mod_b, p_hyb, n_sampled=5, temp=0.72)
        rh = record_candidates("gemma4_hybrid", item, item["text"], gens_h)
        all_rows.extend(rh)

        log(
            f"[{idx:02d}/15 {item['id']}] base clean={sum(x['local_clean'] for x in rb)}/8 "
            f"(greedy_ok={rb[0]['local_clean']}, wed={rb[0]['word_edit_pct']}%) | "
            f"hybrid clean={sum(x['local_clean'] for x in rh)}/6 (greedy_ok={rh[0]['local_clean']})"
        )
    del mod_b, tok_b
    free_gpu()

    # --- PHASE 2: Instruction-Tuned (`google/gemma-4-E4B-it`) for `gemma4_it` ---
    tok_i, mod_i = load_gemma4_text_lm(IT_REPO)
    for idx, item in enumerate(pilot, 1):
        fs = select_fewshots(fewshots, item["source"], k=4)
        p_it = build_it_prompt(tok_i, fs, item["source"], item["text"], item["diagnostics"])
        gens_i = generate_candidates(tok_i, mod_i, p_it, n_sampled=7, temp=0.75)
        ri = record_candidates("gemma4_it", item, item["text"], gens_i)
        all_rows.extend(ri)
        log(
            f"[{idx:02d}/15 {item['id']}] it clean={sum(x['local_clean'] for x in ri)}/8 "
            f"(greedy_ok={ri[0]['local_clean']}, wed={ri[0]['word_edit_pct']}%)"
        )
    del mod_i, tok_i
    free_gpu()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for arm in ("gemma4_base", "gemma4_hybrid", "gemma4_it"):
        sub = [x for x in all_rows if x["arm"] == arm]
        gr = [x for x in sub if x["greedy"]]
        log(
            f"SUMMARY {arm:14s}: total_clean={sum(x['local_clean'] for x in sub)}/{len(sub)} | "
            f"greedy_clean={sum(x['local_clean'] for x in gr)}/{len(gr)} | "
            f"passages_with_>=1_clean={len({x['id'] for x in sub if x['local_clean']})}/15"
        )


if __name__ == "__main__":
    main()
