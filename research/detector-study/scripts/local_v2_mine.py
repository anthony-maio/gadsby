"""Local RTX 4080 ReST-EM / v2 Teacher Mining + Proofreading + Strict Audit + Dataset Builder.

Mines 800 fresh, disjoint training passages (160/genre from runs/distill-v2-1224/new_inputs.jsonl):
  - 600 passages x 4 samples with Qwen3-1.7B-Base + v1 adapter_dpo (high evasion yield, zero leakage)
  - 200 passages x 3 samples with Qwen3-4B-Base few-shot (teacher diversity)

Smart pre-screen (Open Pangram RoBERTa + two-way DeBERTa-v3 NLI — Ouroboros 100% UNTOUCHED!):
  - Keeps ALL RoBERTa non-AI (or score <= 0.55) candidates for proofreading + strict audit
  - Keeps top 1 high-RoBERTa faithful candidate per passage (for DPO evasion negatives)
  - Keeps top 1 unfaithful candidate per passage (for DPO fidelity negatives)

Upgraded proofreading + Quantifier/Entity-Strict Blind A/B Judge (Qwen3-4B, BF16):
  - Fixes comma splices, fragments, lowercase starts, repeated filler adjectives, typos
  - Explicitly flags quantifier/entity shifts ("several"->"all", "pets"->"dogs"), prose flaws

Final scoring & v2 dataset construction (Smaug E4B + Open Pangram RoBERTa + two-way NLI):
  - Merges with v1 hygiene-passing clean wins
  - Builds runs/distill-v2-1224/sft_train.jsonl and 3-way dpo_train.jsonl (evasion + fidelity + prose)
"""

import gc
import hashlib
import importlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

import local_checks
import prose_hygiene

RUN_DIR = ROOT / "runs/distill-v2-1224"
V1_ADAPTER = ROOT / "runs/distill-1219/train_out/adapter_dpo"
V1_SCORED = ROOT / "runs/distill-1219/scored_mined.jsonl"
FEWSHOT_PATH = STUDY / "data/fewshot.jsonl"

BASE_17B = "Qwen/Qwen3-1.7B-Base"
BASE_4B = "Qwen/Qwen3-4B-Base"
INST_4B = "Qwen/Qwen3-4B"
SMAUG_REPO = "abacusai/Smaug-AI-Text-Detector-E4B"
SMAUG_REV = "b8060e1fef0bf5241991cd0a4dccdfd3a4820dd9"
ROBERTA_REPO = "pangram/editlens_roberta-large"
ROBERTA_REV = "f93e1ace74528cfb48f337ab2fe946fb71a728cb"
NLI_REPO = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_REV = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"

PROMPT_TEMPLATE = (
    "Rewrite the following passage in plain, natural human prose while keeping every fact, "
    "name, number, and meaning intact.\n\n"
    "Passage:\n{orig}\n\n"
    "Rewrite:\n"
)

CLEAN_PROMPT = """Proofread the passage below with MINIMAL edits so it reads as clean, natural English.
Fix ONLY these issues:
- spelling typos and missing spaces after punctuation
- lowercase sentence starts or missing subjects/fragments (e.g. "Just got this book, son wanted..." -> "We just got this book, and my son wanted...")
- comma splices (split with a period or add a conjunction)
- accidentally duplicated sentences (delete the duplicate)
- clearly broken grammar or awkward repetition of the same filler adjective (e.g. repeating "great" 3+ times)

DO NOT formalize, inflate, or rewrite into polished corporate/AI prose. Keep the plain, direct human wording and tone.
Output ONLY the proofread passage with no commentary.

{text}"""

STRICT_AB_JUDGE_PROMPT = """You are a strict editor auditing PASSAGE A and PASSAGE B (one is the reference, one is a rewrite, in random order).

PASSAGE A:
{a}

PASSAGE B:
{b}

Treat {orig_side} as the REFERENCE and {cand_side} as the REWRITE.
Check EVERY detail carefully:
1. contradiction: Does the REWRITE contradict or reverse any claim, opinion, or recommendation?
2. quantifier_or_entity_shift: Does the REWRITE alter a quantifier, scope, or category? (Examples: "several" -> "all", "some" -> "every", "pets" -> "dogs", "multiple days" -> "one day" MUST be flagged true.)
3. added: Does the REWRITE invent ANY fact, event, or detail not in the REFERENCE?
4. dropped: Does the REWRITE omit any meaningful fact, condition, name, number, or point?
5. surface_defects: Does the REWRITE have ANY typos, missing spaces, comma splices, sentence fragments, lowercase starts, duplicated sentences, or clumsy repetition (e.g. repeating "great" 3+ times)?
6. better_prose: Blindly comparing PASSAGE A vs PASSAGE B as a human reader, which reads cleaner and more naturally? Return "A", "B", or "tie".

First write ONE short line starting with "DIFFS:" listing any concrete discrepancies or prose flaws (or "none").
Then end with ONE line in this exact JSON format:
VERDICT: {{"contradiction": false, "quantifier_or_entity_shift": false, "added": false, "dropped": false, "surface_defects": false, "better_prose": "tie"}}"""


def log(msg: str):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(p: Path, rows):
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


def snap_path(repo: str, rev: str) -> Path:
    p = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / rev
    )
    if not p.is_dir():
        raise FileNotFoundError(f"Missing local snapshot {p}")
    return p


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_gen(raw: str) -> str:
    t = raw.strip().split("\nPolished:")[0].split("\n\nPolished")[0].split("\nPassage:")[0].split("\n\n")[0]
    return " ".join(t.split()).strip()


@torch.inference_mode()
def generate_batch(model, tok, prompts, n_draws, temp=0.85, batch_size=16, max_new=220, seed_base=200):
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    out_all = [[] for _ in range(len(prompts))]
    for start in range(0, len(prompts), batch_size):
        bp = prompts[start : start + batch_size]
        enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        in_len = enc["input_ids"].shape[1]
        for d in range(n_draws):
            torch.manual_seed(seed_base + d)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=temp,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for i in range(len(bp)):
                txt = tok.decode(gen[i, in_len:], skip_special_tokens=True)
                out_all[start + i].append(clean_gen(txt))
        if (start + batch_size) % 128 == 0 or start + batch_size >= len(prompts):
            log(f"    generated {min(start + batch_size, len(prompts))}/{len(prompts)} passages")
    return out_all


@torch.inference_mode()
def score_roberta(unique: dict) -> dict:
    p = snap_path(ROBERTA_REPO, ROBERTA_REV)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(p, local_files_only=True).cuda().eval()
    out = {}
    items = list(unique.items())
    for i in range(0, len(items), 16):
        batch = items[i : i + 16]
        enc = tok([t for _, t in batch], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        probs = clf(**enc).logits.float().softmax(dim=-1)
        buckets = probs.argmax(dim=-1).cpu().tolist()
        scores = ((probs * torch.arange(4, device=probs.device)).sum(dim=-1) / 3.0).cpu().tolist()
        for (h, _), b, s in zip(batch, buckets, scores):
            out[h] = {"label": ("Human", "Mixed", "Mixed", "AI")[b], "score": float(s)}
    del clf
    free_gpu()
    return out


@torch.inference_mode()
def score_nli(pairs: list) -> list:
    p = snap_path(NLI_REPO, NLI_REV)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(p, local_files_only=True).cuda().eval()
    fwd, rev = [], []
    bs = 16
    for i in range(0, len(pairs), bs):
        batch = pairs[i : i + bs]
        origs = [a for a, _ in batch]
        cands = [b for _, b in batch]
        ef = tok(origs, cands, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        fwd.extend(clf(**ef).logits.float().softmax(dim=-1)[:, 0].cpu().tolist())
        er = tok(cands, origs, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        rev.extend(clf(**er).logits.float().softmax(dim=-1)[:, 0].cpu().tolist())
    del clf
    free_gpu()
    return list(zip(fwd, rev))


@torch.inference_mode()
def score_smaug_local(unique: dict) -> dict:
    p = snap_path(SMAUG_REPO, SMAUG_REV)
    opts = {"local_files_only": True, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained(p, **opts)
    model = AutoModel.from_pretrained(p, dtype=torch.bfloat16, **opts).cuda().eval()
    module = type(model).__module__
    scoring = importlib.import_module(module.rsplit(".", 1)[0] + ".scoring")

    hashes = list(unique.keys())
    texts = [scoring.norm_text(unique[h]) for h in hashes]
    f_lin = torch.linspace(0, 1, model.config.num_share_buckets, device=model.device)
    proj = torch.stack(
        [
            (1 - 2 * f_lin).clamp_min(0),
            (1 - 2 * (f_lin - 0.5).abs()).clamp_min(0),
            (2 * f_lin - 1).clamp_min(0),
        ],
        dim=1,
    )
    encoded = tokenizer(texts, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = [e[1:] for e in encoded["offset_mapping"]]
    cfg = model.config
    preps = [None] * len(hashes)

    for size, group in groupby(sorted(range(len(hashes)), key=lambda i: len(ids[i])), key=lambda i: len(ids[i])):
        if size > cfg.window_tokens:
            for j in group:
                tok_p, pri, offsets[j] = model._token_probs(texts[j], tokenizer, 2)
                data = {"probs": tok_p, "segp": np.broadcast_to(pri, tok_p.shape), "offsets": offsets[j]}
                preps[j] = scoring.prepare(data, texts[j])
            continue
        indices = list(group)
        width = min(8, max(1, 4096 // (2 * size - 1)))
        pos = 0
        while pos < len(indices):
            chunk = indices[pos : pos + width]
            try:
                x_t = torch.tensor([ids[j] for j in chunk], dtype=torch.long, device=model.device)
                seq = torch.cat([x_t, x_t[:, 1:]], dim=1)
                heads = model(input_ids=seq, attention_mask=torch.ones_like(seq))
                tok_probs = torch.softmax(heads.token_logits[:, x_t.shape[1] :].float(), -1).cpu().numpy()
                shares = torch.softmax(heads.window_logits.float(), -1)
                pr_cat = torch.cat([row @ proj for row in shares.split(1)])
                priors = (pr_cat / pr_cat.sum(dim=1, keepdim=True)).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                width = max(1, len(chunk) // 2)
                continue
            for j, tp, pr in zip(chunk, tok_probs, priors):
                data = {"probs": tp, "segp": np.broadcast_to(pr, tp.shape), "offsets": offsets[j]}
                preps[j] = scoring.prepare(data, texts[j])
            pos += len(chunk)

    order = sorted(range(len(hashes)), key=lambda i: len(offsets[i]))
    out = {}
    verdict_map = {"human": "Human", "mixed": "Mixed", "ai": "AI"}
    for i in range(0, len(order), 256):
        js = order[i : i + 256]
        decs = scoring.decode_prepared([preps[j] for j in js], cfg.scoring_params, with_marginals=True)
        for j, dec in zip(js, decs):
            marg = dec["marginals"].astype(np.float64)
            doc_pct = float(marg[:, 1:].sum(1).mean())
            out[hashes[j]] = {
                "label": verdict_map.get(dec["verdict"], dec["verdict"]),
                "score": round(doc_pct, 6),
            }
    del model
    free_gpu()
    return out


def main():
    all_new = read_jsonl(RUN_DIR / "new_inputs.jsonl")
    fewshot = read_jsonl(FEWSHOT_PATH)

    # Balanced split across 5 genres: 120/genre (600) for dpo17b-v1 ReST-EM, 40/genre (200) for 4B-Base diversity
    by_g = defaultdict(list)
    for x in all_new:
        by_g[x["source"]].append(x)
    pool_dpo, pool_4b = [], []
    for g in sorted(by_g.keys()):
        pool_dpo.extend(by_g[g][:120])
        pool_4b.extend(by_g[g][120:160])
    log(f"Mining pool: {len(pool_dpo)} passages (dpo17b-v1 x4) + {len(pool_4b)} passages (Qwen3-4B-Base x3)")

    raw_cands = []
    seen = set()

    # ---- Stage 1a: dpo17b-v1 generation (600 x 4 = 2,400)
    log("Stage 1a: Loading Qwen3-1.7B-Base + v1 adapter_dpo...")
    t0 = time.time()
    tok17 = AutoTokenizer.from_pretrained(BASE_17B)
    base17 = AutoModelForCausalLM.from_pretrained(BASE_17B, dtype=torch.bfloat16).cuda()
    m17 = PeftModel.from_pretrained(base17, str(V1_ADAPTER)).merge_and_unload().eval()
    p17 = [PROMPT_TEMPLATE.format(orig=x["text"]) for x in pool_dpo]
    gens17 = generate_batch(m17, tok17, p17, n_draws=4, temp=0.82, batch_size=24, max_new=210, seed_base=300)
    del m17, base17
    free_gpu()

    for x, draws in zip(pool_dpo, gens17):
        orig = x["text"]
        for k, cand in enumerate(draws):
            if len(cand.split()) < 25 or cand.strip() == orig.strip():
                continue
            if local_checks.check(orig, cand):
                continue
            wed = word_edit_distance_ratio(orig, cand)
            if not (0.15 <= wed <= 0.65):
                continue
            h = digest(cand)
            if (x["id"], h) in seen:
                continue
            seen.add((x["id"], h))
            raw_cands.append(
                {
                    "id": x["id"],
                    "source": x["source"],
                    "teacher": "dpo17b_v1",
                    "orig_text": orig,
                    "raw_text": cand,
                    "raw_sha256": h,
                    "raw_wed": round(wed, 4),
                }
            )
    log(f"Stage 1a done in {time.time()-t0:.0f}s: {len(raw_cands)} valid dpo17b_v1 candidates.")

    # ---- Stage 1b: Qwen3-4B-Base few-shot generation (200 x 3 = 600)
    log("Stage 1b: Loading local Qwen3-4B-Base for teacher diversity...")
    t0 = time.time()
    tok4 = AutoTokenizer.from_pretrained(BASE_4B)
    m4 = AutoModelForCausalLM.from_pretrained(BASE_4B, dtype=torch.bfloat16).cuda().eval()
    p4 = []
    for x in pool_4b:
        ex = [f for f in fewshot if f["source"] == x["source"]]
        p = "Below, polished text is rewritten back into the way a person originally wrote it.\n\n"
        p += "".join(f"Polished: {f['polished']}\nOriginal: {f['original']}\n\n" for f in ex)
        p4.append(p + f"Polished: {x['text']}\nOriginal:")
    gens4 = generate_batch(m4, tok4, p4, n_draws=3, temp=0.88, batch_size=8, max_new=210, seed_base=400)
    del m4
    free_gpu()

    n4 = 0
    for x, draws in zip(pool_4b, gens4):
        orig = x["text"]
        for k, cand in enumerate(draws):
            if len(cand.split()) < 25 or cand.strip() == orig.strip():
                continue
            if local_checks.check(orig, cand):
                continue
            wed = word_edit_distance_ratio(orig, cand)
            if not (0.15 <= wed <= 0.65):
                continue
            h = digest(cand)
            if (x["id"], h) in seen:
                continue
            seen.add((x["id"], h))
            raw_cands.append(
                {
                    "id": x["id"],
                    "source": x["source"],
                    "teacher": "base4b_fewshot",
                    "orig_text": orig,
                    "raw_text": cand,
                    "raw_sha256": h,
                    "raw_wed": round(wed, 4),
                }
            )
            n4 += 1
    log(f"Stage 1b done in {time.time()-t0:.0f}s: {n4} valid base4b candidates (total raw={len(raw_cands)}).")

    # ---- Stage 2: Fast Pre-screen with Open Pangram RoBERTa + Two-Way NLI (Ouroboros untouched!)
    log("Stage 2: Pre-screening raw candidates with RoBERTa + two-way NLI...")
    t0 = time.time()
    raw_rob = score_roberta({r["raw_sha256"]: r["raw_text"] for r in raw_cands})
    raw_nli = score_nli([(r["orig_text"], r["raw_text"]) for r in raw_cands])
    for r, (pf, pr) in zip(raw_cands, raw_nli):
        r["pre_rob"] = raw_rob[r["raw_sha256"]]
        r["pre_nli_min"] = round(min(pf, pr), 4)

    # Select high-value subset for proofreading & strict judge:
    # per passage: up to 2 best low-RoBERTa candidates (score <= 0.55) + up to 1 high-RoBERTa (evasion neg) + up to 1 low-NLI (fidelity neg)
    by_pid = defaultdict(list)
    for r in raw_cands:
        by_pid[r["id"]].append(r)

    to_polish = []
    direct_negs = []
    for pid, cs in by_pid.items():
        low_rob = sorted([c for c in cs if c["pre_rob"]["score"] <= 0.55 and c["pre_nli_min"] >= 0.45], key=lambda c: c["pre_rob"]["score"])
        if not low_rob:
            continue
        chosen_hashes = set()
        for c in low_rob[:2]:
            to_polish.append(c)
            chosen_hashes.add(c["raw_sha256"])
        # Keep 1 evasion negative (high RoBERTa, high NLI) and 1 fidelity negative (low NLI)
        high_rob = [c for c in cs if c["raw_sha256"] not in chosen_hashes and c["pre_rob"]["score"] >= 0.85 and c["pre_nli_min"] >= 0.65]
        if high_rob:
            neg = max(high_rob, key=lambda c: c["pre_rob"]["score"])
            neg["role_hint"] = "evasion_neg"
            direct_negs.append(neg)
            chosen_hashes.add(neg["raw_sha256"])
        low_nli = [c for c in cs if c["raw_sha256"] not in chosen_hashes and c["pre_nli_min"] < 0.40]
        if low_nli:
            neg = min(low_nli, key=lambda c: c["pre_rob"]["score"])
            neg["role_hint"] = "fidelity_neg"
            direct_negs.append(neg)
            chosen_hashes.add(neg["raw_sha256"])

    log(f"Stage 2 done in {time.time()-t0:.0f}s: {len(to_polish)} promising candidates to proofread+audit, {len(direct_negs)} direct DPO negatives.")

    # ---- Stage 3: Upgraded Proofreading + Quantifier-Strict Blind A/B Judge with local Qwen3-4B
    log("Stage 3: Loading local Qwen3-4B for upgraded proofreading + strict blind A/B judge...")
    t0 = time.time()
    tok_i = AutoTokenizer.from_pretrained(INST_4B)
    tok_i.padding_side = "left"
    if tok_i.pad_token_id is None:
        tok_i.pad_token_id = tok_i.eos_token_id
    m_i = AutoModelForCausalLM.from_pretrained(INST_4B, dtype=torch.bfloat16).cuda().eval()

    def run_chat_greedy(prompts_list, max_new=240, bs=16):
        res = []
        for start in range(0, len(prompts_list), bs):
            bp = prompts_list[start : start + bs]
            enc = tok_i(bp, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = m_i.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tok_i.pad_token_id,
                    eos_token_id=tok_i.eos_token_id,
                )
            for i in range(len(bp)):
                res.append(tok_i.decode(gen[i, in_len:], skip_special_tokens=True).strip())
            if (start + bs) % 128 == 0 or start + bs >= len(prompts_list):
                log(f"    chat {min(start + bs, len(prompts_list))}/{len(prompts_list)}")
        return res

    # 3a. Proofread
    clean_chats = [
        tok_i.apply_chat_template(
            [{"role": "user", "content": CLEAN_PROMPT.format(text=r["raw_text"])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in to_polish
    ]
    cleaned_outs = run_chat_greedy(clean_chats, max_new=240, bs=16)

    for r, co in zip(to_polish, cleaned_outs):
        cleaned = " ".join(co.split()).strip()
        if len(cleaned.split()) < 25 or local_checks.check(r["orig_text"], cleaned):
            cleaned = r["raw_text"]
        r["clean_text"] = cleaned
        r["clean_sha256"] = digest(cleaned)
        r["clean_wed"] = round(word_edit_distance_ratio(r["orig_text"], cleaned), 4)
        r["hygiene_fails"] = prose_hygiene.check_hygiene(r["orig_text"], cleaned)
        r["hygiene_pass"] = (len(r["hygiene_fails"]) == 0)
        r["raw_hygiene_pass"] = (len(prose_hygiene.check_hygiene(r["orig_text"], r["raw_text"])) == 0)

    # 3b. Quantifier-strict blind A/B judge on proofread candidates
    rng = random.Random(20261224)
    judge_chats, flips = [], []
    for r in to_polish:
        flip = rng.random() < 0.5
        flips.append(flip)
        if flip:
            a, b, os_, cs_ = r["clean_text"], r["orig_text"], "PASSAGE B", "PASSAGE A"
        else:
            a, b, os_, cs_ = r["orig_text"], r["clean_text"], "PASSAGE A", "PASSAGE B"
        judge_chats.append(
            tok_i.apply_chat_template(
                [{"role": "user", "content": STRICT_AB_JUDGE_PROMPT.format(a=a, b=b, orig_side=os_, cand_side=cs_)}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    judge_outs = run_chat_greedy(judge_chats, max_new=240, bs=16)
    del m_i
    free_gpu()

    n_mp = n_acc = 0
    for r, flip, txt in zip(to_polish, flips, judge_outs):
        m = re.findall(r"VERDICT:\s*(\{.*?\})", txt, re.S)
        v = None
        if m:
            try:
                v = json.loads(m[-1])
            except Exception:
                v = None
        meaning_pass = False
        surface_clean = False
        prose = "unknown"
        if isinstance(v, dict):
            meaning_pass = (
                v.get("contradiction") is False
                and v.get("quantifier_or_entity_shift") is False
                and v.get("added") is False
                and v.get("dropped") is False
            )
            surface_clean = (v.get("surface_defects") is False)
            bp = str(v.get("better_prose", "")).strip().upper()
            if bp == "TIE":
                prose = "tie"
            elif bp in ("A", "B"):
                prose = "better" if ((bp == "A" and flip) or (bp == "B" and not flip)) else "worse"
        r["judge_verdict"] = v
        r["meaning_pass"] = meaning_pass
        r["surface_clean"] = surface_clean
        r["prose"] = prose
        r["judge_pass"] = bool(meaning_pass and surface_clean and prose in ("better", "tie") and r["hygiene_pass"])
        r["judge_raw"] = txt[:320]
        if meaning_pass:
            n_mp += 1
        if r["judge_pass"]:
            n_acc += 1
    log(f"Stage 3 done in {time.time()-t0:.0f}s: meaning_pass={n_mp}/{len(to_polish)}, strict_acc={n_acc}/{len(to_polish)}.")

    # ---- Stage 4: Score all proofread candidates on Open Pangram RoBERTa + Two-Way NLI + Smaug E4B!
    log("Stage 4: Scoring proofread candidates on RoBERTa, two-way NLI, and Smaug E4B...")
    t0 = time.time()
    unique_clean = {r["clean_sha256"]: r["clean_text"] for r in to_polish}
    rob_clean = score_roberta(unique_clean)
    nli_clean = score_nli([(r["orig_text"], r["clean_text"]) for r in to_polish])
    smaug_clean = score_smaug_local(unique_clean)

    for r, (pf, pr) in zip(to_polish, nli_clean):
        ch = r["clean_sha256"]
        r["smaug"] = smaug_clean[ch]
        r["roberta"] = rob_clean[ch]
        r["two_det_mean"] = round(0.5 * (r["smaug"]["score"] + r["roberta"]["score"]), 4)
        r["both_human"] = (r["smaug"]["label"] == "Human" and r["roberta"]["label"] == "Human")
        r["nli_fwd"] = round(pf, 4)
        r["nli_rev"] = round(pr, 4)
        r["nli_min"] = round(min(pf, pr), 4)
        r["pool"] = "v2"
        r["strict_clean"] = bool(r["judge_pass"] and r["hygiene_pass"] and r["nli_min"] >= 0.60)
    log(f"Stage 4 done in {time.time()-t0:.0f}s: {sum(r['strict_clean'] and r['both_human'] for r in to_polish)} strict_clean + both_human in v2!")

    write_jsonl(RUN_DIR / "mined_v2_scored.jsonl", to_polish)
    write_jsonl(RUN_DIR / "direct_negs.jsonl", direct_negs)

    # ---- Stage 5: Build v2 SFT + 3-way (Evasion + Fidelity + Prose) DPO datasets
    by_id_pos = defaultdict(list)
    by_id_all = defaultdict(list)
    for r in to_polish:
        by_id_all[r["id"]].append(r)
        if r["strict_clean"] and (r["both_human"] or r["two_det_mean"] <= 0.30):
            by_id_pos[r["id"]].append(r)

    # Also merge v1 strict-hygiene wins
    v1_added = 0
    if V1_SCORED.exists():
        for r in read_jsonl(V1_SCORED):
            h_fails = prose_hygiene.check_hygiene(r["orig_text"], r["clean_text"])
            r["hygiene_pass"] = (len(h_fails) == 0)
            r["pool"] = "v1"
            r["strict_clean"] = bool(r["judge_pass"] and r["hygiene_pass"] and r["nli_min"] >= 0.65)
            by_id_all[r["id"]].append(r)
            if r["strict_clean"] and (r["both_human"] or r["two_det_mean"] <= 0.25):
                by_id_pos[r["id"]].append(r)
                v1_added += 1

    neg_by_id = defaultdict(list)
    for n in direct_negs:
        neg_by_id[n["id"]].append(n)

    sft_rows, dpo_rows = [], []
    stats = Counter()

    for pid, pos_pool in sorted(by_id_pos.items()):
        # Prefer both_human, low detector score, AND lower edit distance!
        best = min(
            pos_pool,
            key=lambda c: (not c["both_human"], c["two_det_mean"] + 0.45 * c["clean_wed"]),
        )
        prompt = PROMPT_TEMPLATE.format(orig=best["orig_text"])
        sft_rows.append(
            {
                "id": pid,
                "source": best["source"],
                "pool": best["pool"],
                "teacher": best.get("teacher", "base8b_v1"),
                "prompt": prompt,
                "completion": best["clean_text"],
                "two_det_mean": best["two_det_mean"],
                "both_human": best["both_human"],
                "nli_min": best["nli_min"],
                "wed": best["clean_wed"],
            }
        )
        stats["sft_total"] += 1
        if best["both_human"]:
            stats["sft_both_human"] += 1

        # 1) Evasion negative (faithful, stayed AI)
        ev_cands = [n for n in neg_by_id[pid] if n["role_hint"] == "evasion_neg"]
        if ev_cands:
            dpo_rows.append(
                {
                    "id": pid,
                    "source": best["source"],
                    "pair_type": "evasion",
                    "prompt": prompt,
                    "chosen": best["clean_text"],
                    "rejected": ev_cands[0]["raw_text"],
                }
            )
            stats["dpo_evasion"] += 1
        else:
            # Check in by_id_all (v1 or v2)
            ev2 = [
                c for c in by_id_all[pid]
                if c["clean_sha256"] != best["clean_sha256"]
                and c["nli_min"] >= 0.60
                and c["two_det_mean"] >= best["two_det_mean"] + 0.35
            ]
            if ev2:
                neg = max(ev2, key=lambda c: c["two_det_mean"])
                dpo_rows.append(
                    {
                        "id": pid,
                        "source": best["source"],
                        "pair_type": "evasion",
                        "prompt": prompt,
                        "chosen": best["clean_text"],
                        "rejected": neg["clean_text"],
                    }
                )
                stats["dpo_evasion"] += 1

        # 2) Fidelity negative (failed meaning/quantifier/NLI)
        fid_cands = [n for n in neg_by_id[pid] if n["role_hint"] == "fidelity_neg"]
        if fid_cands:
            dpo_rows.append(
                {
                    "id": pid,
                    "source": best["source"],
                    "pair_type": "fidelity",
                    "prompt": prompt,
                    "chosen": best["clean_text"],
                    "rejected": fid_cands[0]["raw_text"],
                }
            )
            stats["dpo_fidelity"] += 1
        else:
            fid2 = [
                c for c in by_id_all[pid]
                if c["clean_sha256"] != best["clean_sha256"]
                and (not c.get("meaning_pass", c.get("judge_pass", True)) or c["nli_min"] < 0.45)
            ]
            if fid2:
                neg = min(fid2, key=lambda c: c["two_det_mean"])
                dpo_rows.append(
                    {
                        "id": pid,
                        "source": best["source"],
                        "pair_type": "fidelity",
                        "prompt": prompt,
                        "chosen": best["clean_text"],
                        "rejected": neg["clean_text"],
                    }
                )
                stats["dpo_fidelity"] += 1

        # 3) Prose negative (either raw unproofread version when proofreading fixed real defects,
        #    OR another candidate that failed surface/prose/hygiene!)
        if best.get("raw_text") and best["raw_text"].strip() != best["clean_text"].strip() and not best.get("raw_hygiene_pass", True):
            dpo_rows.append(
                {
                    "id": pid,
                    "source": best["source"],
                    "pair_type": "prose_proofread",
                    "prompt": prompt,
                    "chosen": best["clean_text"],
                    "rejected": best["raw_text"],
                }
            )
            stats["dpo_prose"] += 1
        else:
            pr2 = [
                c for c in by_id_all[pid]
                if c["clean_sha256"] != best["clean_sha256"]
                and c.get("meaning_pass", True)
                and c["nli_min"] >= 0.55
                and (not c["hygiene_pass"] or not c.get("surface_clean", True) or c.get("prose") == "worse")
            ]
            if pr2:
                neg = min(pr2, key=lambda c: c["two_det_mean"])
                dpo_rows.append(
                    {
                        "id": pid,
                        "source": best["source"],
                        "pair_type": "prose_worse",
                        "prompt": prompt,
                        "chosen": best["clean_text"],
                        "rejected": neg["clean_text"],
                    }
                )
                stats["dpo_prose"] += 1

    rng = random.Random(20261224)
    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)
    write_jsonl(RUN_DIR / "sft_train.jsonl", sft_rows)
    write_jsonl(RUN_DIR / "dpo_train.jsonl", dpo_rows)

    summary = {
        "raw_generated": len(raw_cands),
        "polished_audited": len(to_polish),
        "v1_clean_merged_cands": v1_added,
        "sft_count": len(sft_rows),
        "sft_both_human": stats["sft_both_human"],
        "sft_by_genre": dict(Counter(r["source"] for r in sft_rows)),
        "sft_by_teacher": dict(Counter(r["teacher"] for r in sft_rows)),
        "sft_median_wed": round(float(np.median([r["wed"] for r in sft_rows])), 4) if sft_rows else None,
        "dpo_count": len(dpo_rows),
        "dpo_evasion": stats["dpo_evasion"],
        "dpo_fidelity": stats["dpo_fidelity"],
        "dpo_prose": stats["dpo_prose"],
    }
    (RUN_DIR / "dataset_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("Dataset v2 summary:\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
