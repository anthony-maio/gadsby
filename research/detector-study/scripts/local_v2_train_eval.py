"""Local RTX 4080 training (Qwen3-1.7B-Base v2 SFT + 3-way DPO) + held-out eval + blind v1-vs-v2 audit.

Trains rank-16 LoRA from fresh Qwen/Qwen3-1.7B-Base on runs/distill-v2-1224/{sft,dpo}_train.jsonl.
Evaluates sft17b_v2 and dpo17b_v2 on the 60 frozen Step 2 held-out passages (1 greedy + 7 sampled),
scores on Smaug E4B, Open Pangram RoBERTa, 100% HELD-OUT Ouroboros 1.7B, Desklib v1.01, two-way NLI,
and runs a non-truncating quantifier-strict blind A/B quality audit comparing dpo17b_v1, sft17b_v2,
and dpo17b_v2 head-to-head on all 3 Gadsby pillars (detector flip + meaning + prose quality).

Writes results/distill-v2-1224/RESULTS.md and summary.json.
"""

import gc
import hashlib
import importlib
import json
import math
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
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

import local_checks
import prose_hygiene

RUN_DIR = ROOT / "runs/distill-v2-1224"
V1_GENS = ROOT / "runs/distill-1219/train_out/heldout_gens.jsonl"
HELDOUT_PATH = ROOT / "runs/frontier-1219/inputs.jsonl"
OUT_DIR = STUDY / "results/distill-v2-1224"

BASE_MODEL = "Qwen/Qwen3-1.7B-Base"
JUDGE_MODEL = "Qwen/Qwen3-4B"
SMAUG_REPO = "abacusai/Smaug-AI-Text-Detector-E4B"
SMAUG_REV = "b8060e1fef0bf5241991cd0a4dccdfd3a4820dd9"
OURO_REPO = "Jour/ouroboros-detector"
OURO_REV = "04e03a11d40d4d330a66162158f42ce217c5f4ce"
ROBERTA_REPO = "pangram/editlens_roberta-large"
ROBERTA_REV = "f93e1ace74528cfb48f337ab2fe946fb71a728cb"
DESKLIB_REPO = "desklib/ai-text-detector-v1.01"
DESKLIB_REV = "5fdea974cd4287c61674951ec78803aa274e2fb7"
NLI_REPO = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_REV = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"

CORE_DETS = ("smaug", "ouroboros", "roberta")
PROMPT_TEMPLATE = (
    "Rewrite the following passage in plain, natural human prose while keeping every fact, "
    "name, number, and meaning intact.\n\n"
    "Passage:\n{orig}\n\n"
    "Rewrite:\n"
)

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


def train_sft(model, tokenizer, sft_rows, epochs=3, lr=1.5e-4, grad_accum=4):
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(sft_rows) * epochs / grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=lr * 0.1)
    eos = tokenizer.eos_token or ""
    rng = random.Random(20261224)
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
        log(f"  SFT v2 epoch {ep}/{epochs}: mean_loss={ep_loss / len(order):.4f} (steps={step})")


def seq_logprob(model, prompt_ids, comp_ids):
    ids = prompt_ids + comp_ids
    input_t = torch.tensor([ids], dtype=torch.long, device="cuda")
    logits = model(input_ids=input_t).logits[0, len(prompt_ids) - 1 : len(ids) - 1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    target = torch.tensor(comp_ids, dtype=torch.long, device="cuda")
    return logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum()


def train_dpo(model, tokenizer, dpo_rows, epochs=2, lr=1.5e-5, beta=0.1, grad_accum=4):
    if not dpo_rows:
        log("  DPO v2 skipped: 0 pairs.")
        return
    eos = tokenizer.eos_token or ""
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
    log(f"  DPO v2 precomputed reference logprobs for {len(cached)} pairs.")

    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(cached) * epochs / grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=lr * 0.1)
    rng = random.Random(20261225)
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
        log(f"  DPO v2 epoch {ep}/{epochs}: mean_loss={ep_loss / len(order):.4f}, pair_acc={ep_acc}/{len(order)}")


@torch.inference_mode()
def generate_heldout(model, tokenizer, heldout, arm_name, batch_size=20):
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    prompts = [PROMPT_TEMPLATE.format(orig=x["text"]) for x in heldout]
    rows = []
    for mode, n_draws, do_sample, temp in (("greedy", 1, False, 1.0), ("sample", 7, True, 0.8)):
        for start in range(0, len(heldout), batch_size):
            bx = heldout[start : start + batch_size]
            bp = prompts[start : start + batch_size]
            enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
            in_len = enc["input_ids"].shape[1]
            for draw in range(n_draws):
                k = 0 if mode == "greedy" else (draw + 1)
                torch.manual_seed(2000 + k)
                kw = dict(
                    max_new_tokens=220,
                    do_sample=do_sample,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                if do_sample:
                    kw["temperature"] = temp
                    kw["top_p"] = 0.95
                out_ids = model.generate(**enc, **kw)
                for i, x in enumerate(bx):
                    cand = clean_gen(tokenizer.decode(out_ids[i, in_len:], skip_special_tokens=True))
                    orig = x["text"]
                    fails = local_checks.check(orig, cand) if cand.strip() != orig.strip() else ["unchanged"]
                    hyg_fails = prose_hygiene.check_hygiene(orig, cand)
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
                            "hygiene_fails": hyg_fails,
                            "hygiene_pass": (len(hyg_fails) == 0),
                        }
                    )
    log(
        f"  {arm_name}: {len(rows)} gens | local_pass={sum(r['local_pass'] for r in rows)}/{len(rows)} "
        f"| greedy_pass={sum(r['greedy'] and r['local_pass'] for r in rows)}/{len(heldout)} "
        f"| greedy_hygiene={sum(r['greedy'] and r['local_pass'] and r['hygiene_pass'] for r in rows)}/{len(heldout)}"
    )
    return rows


@torch.inference_mode()
def score_all_detectors(unique: dict) -> dict:
    scores = {h: {} for h in unique}

    # 1. Ouroboros 1.7B (100% HELD-OUT)
    log(f"Scoring {len(unique)} texts with 100% HELD-OUT Ouroboros 1.7B...")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    ouro_src = Path.home() / ".cache/gadsby-probes/ouroboros-9088b72/src"
    if ouro_src.is_dir() and str(ouro_src) not in sys.path:
        sys.path.insert(0, str(ouro_src))
    from ouroboros.infer.predict import Predictor

    om = Predictor.from_pretrained(snap_path(OURO_REPO, OURO_REV), device="cuda")
    for h, t in unique.items():
        r = om.predict(t)
        scores[h]["ouroboros"] = {
            "label": {"human": "Human", "mixed": "Mixed", "ai": "AI"}[r.document_label],
            "score": float(r.weighted_ai_fraction),
        }
    del om
    free_gpu()

    # 2. Open Pangram RoBERTa
    log(f"Scoring {len(unique)} texts with Open Pangram RoBERTa...")
    rp = snap_path(ROBERTA_REPO, ROBERTA_REV)
    rtok = AutoTokenizer.from_pretrained(rp, local_files_only=True)
    rclf = AutoModelForSequenceClassification.from_pretrained(rp, local_files_only=True).cuda().eval()
    items = list(unique.items())
    for i in range(0, len(items), 16):
        b = items[i : i + 16]
        enc = rtok([t for _, t in b], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        probs = rclf(**enc).logits.float().softmax(dim=-1)
        bks = probs.argmax(dim=-1).cpu().tolist()
        scs = ((probs * torch.arange(4, device=probs.device)).sum(dim=-1) / 3.0).cpu().tolist()
        for (h, _), bk, sc in zip(b, bks, scs):
            scores[h]["roberta"] = {"label": ("Human", "Mixed", "Mixed", "AI")[bk], "score": float(sc)}
    del rclf
    free_gpu()

    # 3. Desklib v1.01
    log(f"Scoring {len(unique)} texts with Desklib v1.01...")
    from safetensors.torch import load_file
    from transformers import AutoConfig

    dp = snap_path(DESKLIB_REPO, DESKLIB_REV)
    dtok = AutoTokenizer.from_pretrained(dp, local_files_only=True)
    w = load_file(dp / "model.safetensors")
    head = torch.nn.Linear(w["classifier.weight"].shape[1], 1)
    head.load_state_dict({k.removeprefix("classifier."): v for k, v in w.items() if k.startswith("classifier.")})
    head = head.cuda().eval()
    bb = AutoModel.from_config(AutoConfig.from_pretrained(dp, local_files_only=True))
    bb.load_state_dict({k.removeprefix("model."): v for k, v in w.items() if k.startswith("model.")}, strict=True)
    bb = bb.cuda().eval()
    for h, t in items:
        enc = dtok(t, return_tensors="pt", truncation=True, max_length=768).to("cuda")
        hid = bb(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1)
        sc = head((hid * m).sum(dim=1) / m.sum(dim=1)).sigmoid().item()
        scores[h]["desklib"] = {"label": "AI" if sc >= 0.5 else "Human", "score": float(sc)}
    del bb, head
    free_gpu()

    # 4. Smaug E4B (local BF16)
    log(f"Scoring {len(unique)} texts with Smaug E4B...")
    sp = snap_path(SMAUG_REPO, SMAUG_REV)
    opts = {"local_files_only": True, "trust_remote_code": True}
    stok = AutoTokenizer.from_pretrained(sp, **opts)
    sm = AutoModel.from_pretrained(sp, dtype=torch.bfloat16, **opts).cuda().eval()
    module = type(sm).__module__
    scoring = importlib.import_module(module.rsplit(".", 1)[0] + ".scoring")
    hashes = list(unique.keys())
    texts = [scoring.norm_text(unique[h]) for h in hashes]
    f_lin = torch.linspace(0, 1, sm.config.num_share_buckets, device=sm.device)
    proj = torch.stack(
        [(1 - 2 * f_lin).clamp_min(0), (1 - 2 * (f_lin - 0.5).abs()).clamp_min(0), (2 * f_lin - 1).clamp_min(0)],
        dim=1,
    )
    encoded = stok(texts, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = [e[1:] for e in encoded["offset_mapping"]]
    cfg = sm.config
    preps = [None] * len(hashes)
    for size, group in groupby(sorted(range(len(hashes)), key=lambda i: len(ids[i])), key=lambda i: len(ids[i])):
        if size > cfg.window_tokens:
            for j in group:
                tp, pri, offsets[j] = sm._token_probs(texts[j], stok, 2)
                preps[j] = scoring.prepare({"probs": tp, "segp": np.broadcast_to(pri, tp.shape), "offsets": offsets[j]}, texts[j])
            continue
        indices = list(group)
        width = min(8, max(1, 4096 // (2 * size - 1)))
        pos = 0
        while pos < len(indices):
            chunk = indices[pos : pos + width]
            try:
                x_t = torch.tensor([ids[j] for j in chunk], dtype=torch.long, device=sm.device)
                seq = torch.cat([x_t, x_t[:, 1:]], dim=1)
                heads = sm(input_ids=seq, attention_mask=torch.ones_like(seq))
                tp_arr = torch.softmax(heads.token_logits[:, x_t.shape[1] :].float(), -1).cpu().numpy()
                sh = torch.softmax(heads.window_logits.float(), -1)
                pc = torch.cat([row @ proj for row in sh.split(1)])
                pr_arr = (pc / pc.sum(dim=1, keepdim=True)).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                width = max(1, len(chunk) // 2)
                continue
            for j, tp, pr in zip(chunk, tp_arr, pr_arr):
                preps[j] = scoring.prepare({"probs": tp, "segp": np.broadcast_to(pr, tp.shape), "offsets": offsets[j]}, texts[j])
            pos += len(chunk)
    order = sorted(range(len(hashes)), key=lambda i: len(offsets[i]))
    vmap = {"human": "Human", "mixed": "Mixed", "ai": "AI"}
    for i in range(0, len(order), 256):
        js = order[i : i + 256]
        decs = scoring.decode_prepared([preps[j] for j in js], cfg.scoring_params, with_marginals=True)
        for j, dec in zip(js, decs):
            marg = dec["marginals"].astype(np.float64)
            scores[hashes[j]]["smaug"] = {
                "label": vmap.get(dec["verdict"], dec["verdict"]),
                "score": float(marg[:, 1:].sum(1).mean()),
            }
    del sm
    free_gpu()
    return scores


@torch.inference_mode()
def score_nli(pairs: list) -> dict:
    p = snap_path(NLI_REPO, NLI_REV)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(p, local_files_only=True).cuda().eval()
    out = {}
    bs = 16
    for i in range(0, len(pairs), bs):
        b = pairs[i : i + bs]
        ef = tok([a for _, _, a, _ in b], [c for _, _, _, c in b], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pf = clf(**ef).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        er = tok([c for _, _, _, c in b], [a for _, _, a, _ in b], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        pr = clf(**er).logits.float().softmax(dim=-1)[:, 0].cpu().tolist()
        for (pid, h, _, _), f_s, r_s in zip(b, pf, pr):
            out[(pid, h)] = {"fwd": round(f_s, 4), "rev": round(r_s, 4), "min": round(min(f_s, r_s), 4)}
    del clf
    free_gpu()
    return out


@torch.inference_mode()
def run_blind_audit(audit_pairs: list) -> dict:
    """Non-truncating quantifier-strict blind A/B audit with Qwen3-4B (randomized order)."""
    if not audit_pairs:
        return {}
    log(f"Running non-truncating strict blind A/B audit on {len(audit_pairs)} selected outputs (Qwen3-4B)...")
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    m = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL, dtype=torch.bfloat16).cuda().eval()

    rng = random.Random(20261224)
    chats, meta = [], []
    for pid, h, orig, cand in audit_pairs:
        flip = rng.random() < 0.5
        if flip:
            a, b, os_, cs_ = cand, orig, "PASSAGE B", "PASSAGE A"
        else:
            a, b, os_, cs_ = orig, cand, "PASSAGE A", "PASSAGE B"
        chats.append(
            tok.apply_chat_template(
                [{"role": "user", "content": STRICT_AB_JUDGE_PROMPT.format(a=a, b=b, orig_side=os_, cand_side=cs_)}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        meta.append((pid, h, flip))

    out = {}
    bs = 16
    for start in range(0, len(chats), bs):
        bc = chats[start : start + bs]
        bm = meta[start : start + bs]
        enc = tok(bc, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen = m.generate(**enc, max_new_tokens=240, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for i, (pid, h, flip) in enumerate(bm):
            txt = tok.decode(gen[i, in_len:], skip_special_tokens=True).strip()
            mt = re.findall(r"VERDICT:\s*(\{.*?\})", txt, re.S)
            v = None
            if mt:
                try:
                    v = json.loads(mt[-1])
                except Exception:
                    v = None
            mp = sc = False
            prose = "unknown"
            if isinstance(v, dict):
                mp = (
                    v.get("contradiction") is False
                    and v.get("quantifier_or_entity_shift") is False
                    and v.get("added") is False
                    and v.get("dropped") is False
                )
                sc = (v.get("surface_defects") is False)
                bp = str(v.get("better_prose", "")).strip().upper()
                if bp == "TIE":
                    prose = "tie"
                elif bp in ("A", "B"):
                    prose = "better" if ((bp == "A" and flip) or (bp == "B" and not flip)) else "worse"
            out[(pid, h)] = {
                "parsed": (v is not None),
                "verdict": v,
                "meaning_pass": mp,
                "surface_clean": sc,
                "prose": prose,
                "strict_quality_pass": bool(mp and sc and prose in ("better", "tie")),
                "raw": txt[:300],
            }
    del m
    free_gpu()
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_rows = read_jsonl(RUN_DIR / "sft_train.jsonl")
    dpo_rows = read_jsonl(RUN_DIR / "dpo_train.jsonl")
    heldout = read_jsonl(HELDOUT_PATH)
    orig_by_id = {x["id"]: x for x in heldout}
    log(f"Training v2 from fresh Qwen3-1.7B-Base: SFT={len(sft_rows)}, DPO={len(dpo_rows)}, heldout={len(heldout)}")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).cuda()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    # 1. SFT v2
    t0 = time.time()
    train_sft(model, tok, sft_rows, epochs=3, lr=1.5e-4, grad_accum=4)
    model.save_pretrained(RUN_DIR / "adapter_sft_v2")
    log(f"SFT v2 trained in {time.time()-t0:.0f}s. Generating held-out eval...")
    v2_gens = generate_heldout(model, tok, heldout, "sft17b_v2")

    # 2. 3-way DPO v2
    t0 = time.time()
    train_dpo(model, tok, dpo_rows, epochs=2, lr=1.5e-5, beta=0.1, grad_accum=4)
    model.save_pretrained(RUN_DIR / "adapter_dpo_v2")
    log(f"DPO v2 trained in {time.time()-t0:.0f}s. Generating held-out eval...")
    v2_gens.extend(generate_heldout(model, tok, heldout, "dpo17b_v2"))

    write_jsonl(RUN_DIR / "heldout_gens_v2.jsonl", v2_gens)
    del model
    free_gpu()

    # Load v1 dpo17b held-out generations for head-to-head blind comparison!
    v1_dpo = []
    if V1_GENS.exists():
        for r in read_jsonl(V1_GENS):
            if r["arm"] == "dpo17b":
                r = dict(r)
                r["arm"] = "dpo17b_v1"
                r["hygiene_fails"] = prose_hygiene.check_hygiene(orig_by_id[r["id"]]["text"], r["text"])
                r["hygiene_pass"] = (len(r["hygiene_fails"]) == 0)
                v1_dpo.append(r)

    all_gens = v1_dpo + v2_gens
    unique = {x["sha256"]: x["text"] for x in heldout}
    nli_pairs = []
    seen_nli = set()
    for r in all_gens:
        if r["local_pass"]:
            unique[r["sha256"]] = r["text"]
            key = (r["id"], r["sha256"])
            if key not in seen_nli:
                seen_nli.add(key)
                nli_pairs.append((r["id"], r["sha256"], orig_by_id[r["id"]]["text"], r["text"]))

    det_scores = score_all_detectors(unique)
    nli_map = score_nli(nli_pairs)

    by_arm_id = defaultdict(list)
    for r in all_gens:
        if r["local_pass"]:
            nli = nli_map[(r["id"], r["sha256"])]
            r["nli_min"] = nli["min"]
            r["nli_pass"] = (nli["min"] >= 0.50)
        else:
            r["nli_min"] = 0.0
            r["nli_pass"] = False
        by_arm_id[(r["arm"], r["id"])].append(r)

    # Pick greedy + best-of-8 (selected by Smaug+RoBERTa among NLI+hygiene-passing candidates, fallback NLI-only)
    # and run the non-truncating strict blind A/B judge on ALL selected outputs for v1 vs v2!
    arms = ("dpo17b_v1", "sft17b_v2", "dpo17b_v2")
    selected_map = {}
    audit_jobs = []
    seen_audit = set()

    for arm in arms:
        for x in heldout:
            pid, oh = x["id"], x["sha256"]
            cands = by_arm_id[(arm, pid)]
            greedy = next((c for c in cands if c["greedy"] and c["local_pass"]), None)
            # Best-of-8: prefer NLI-pass + hygiene-pass, fallback NLI-pass
            pool_bh = [c for c in cands if c["local_pass"] and c["nli_pass"] and c["hygiene_pass"]]
            if not pool_bh:
                pool_bh = [c for c in cands if c["local_pass"] and c["nli_pass"]]
            best8 = (
                min(
                    pool_bh,
                    key=lambda c: 0.5 * (det_scores[c["sha256"]]["smaug"]["score"] + det_scores[c["sha256"]]["roberta"]["score"]),
                )
                if pool_bh
                else None
            )
            selected_map[(arm, "greedy", pid)] = greedy
            selected_map[(arm, "best8", pid)] = best8
            for obj in (greedy, best8):
                if obj is not None:
                    key = (pid, obj["sha256"])
                    if key not in seen_audit:
                        seen_audit.add(key)
                        audit_jobs.append((pid, obj["sha256"], x["text"], obj["text"]))

    audit_map = run_blind_audit(audit_jobs)

    # Aggregate full metrics across all 3 Gadsby pillars!
    summary = {"n_passages": len(heldout), "arms": {}, "clean_3of3_wins_v2": []}
    for arm in arms:
        summary["arms"][arm] = {}
        for mode in ("greedy", "best8"):
            n_valid = n_nli = n_hyg = n_parsed = n_mp = n_sc = n_prose_ok = n_strict_q = 0
            n_ouro_h = n_smaug_h = n_rob_h = n_3h = 0
            n_joint_ouro = n_joint_3h = 0
            weds = []
            det_means = {d: [] for d in ("smaug", "ouroboros", "roberta", "desklib")}
            for x in heldout:
                pid, oh = x["id"], x["sha256"]
                obj = selected_map[(arm, mode, pid)]
                ch = obj["sha256"] if obj is not None else oh
                for d in ("smaug", "ouroboros", "roberta", "desklib"):
                    det_means[d].append(det_scores[ch][d]["score"] * 100.0)
                if det_scores[ch]["ouroboros"]["label"] == "Human":
                    n_ouro_h += 1
                if det_scores[ch]["smaug"]["label"] == "Human":
                    n_smaug_h += 1
                if det_scores[ch]["roberta"]["label"] == "Human":
                    n_rob_h += 1
                is_3h = all(det_scores[ch][d]["label"] == "Human" for d in CORE_DETS)
                if is_3h:
                    n_3h += 1
                if obj is None:
                    continue
                n_valid += 1
                weds.append(obj["word_edit_dist"] * 100.0)
                if obj["nli_pass"]:
                    n_nli += 1
                if obj["hygiene_pass"]:
                    n_hyg += 1
                au = audit_map[(pid, obj["sha256"])]
                if au["parsed"]:
                    n_parsed += 1
                if au["meaning_pass"]:
                    n_mp += 1
                if au["surface_clean"]:
                    n_sc += 1
                if au["prose"] in ("better", "tie"):
                    n_prose_ok += 1
                # Full strict quality gate: NLI >= 0.50 + deterministic hygiene + quantifier-strict meaning + surface clean + blind prose tie/better!
                full_q = bool(obj["nli_pass"] and obj["hygiene_pass"] and au["strict_quality_pass"])
                if full_q:
                    n_strict_q += 1
                    if det_scores[ch]["ouroboros"]["label"] == "Human":
                        n_joint_ouro += 1
                    if is_3h:
                        n_joint_3h += 1
                        if arm == "dpo17b_v2":
                            summary["clean_3of3_wins_v2"].append(
                                {
                                    "mode": mode,
                                    "id": pid,
                                    "source": x["source"],
                                    "word_edit_pct": round(obj["word_edit_dist"] * 100.0, 1),
                                    "nli_min": obj["nli_min"],
                                    "prose": au["prose"],
                                    "dets": det_scores[ch],
                                    "orig_text": x["text"],
                                    "new_text": obj["text"],
                                }
                            )
            summary["arms"][arm][mode] = {
                "valid": n_valid,
                "nli_pass": n_nli,
                "hygiene_pass": n_hyg,
                "audit_parsed": n_parsed,
                "strict_meaning_pass": n_mp,
                "strict_surface_clean": n_sc,
                "blind_prose_tie_or_better": n_prose_ok,
                "full_quality_pass": n_strict_q,
                "median_wed_pct": round(float(np.median(weds)), 1) if weds else None,
                "ouroboros_human": n_ouro_h,
                "ouroboros_mean_pct": round(float(np.mean(det_means["ouroboros"])), 2),
                "smaug_human": n_smaug_h,
                "smaug_mean_pct": round(float(np.mean(det_means["smaug"])), 2),
                "roberta_human": n_rob_h,
                "roberta_mean_pct": round(float(np.mean(det_means["roberta"])), 2),
                "unanimous_3h": n_3h,
                "joint_clean_heldout_ouro_human": n_joint_ouro,
                "joint_clean_3of3_human": n_joint_3h,
            }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write RESULTS.md
    lines = [
        "# Distilled Qwen3-1.7B-Base v2 vs v1 — 60 frozen held-out passages & blind 3-pillar audit",
        "",
        f"Trained fresh `Qwen/Qwen3-1.7B-Base` rank-16 LoRA (`sft17b_v2` on **{len(sft_rows)}** clean SFT targets, `dpo17b_v2` on **{len(dpo_rows)}** 3-way Evasion/Fidelity/Prose DPO pairs). **Ouroboros 1.7B was never touched in v1 or v2.** Every selected output of `dpo17b_v1`, `sft17b_v2`, and `dpo17b_v2` was audited with a non-truncating quantifier/entity-strict blind A/B judge (`Qwen3-4B`) + two-way DeBERTa-v3 NLI + deterministic `prose_hygiene`.",
        "",
        "## 1. Single-shot unattended greedy rewrite (zero detector reranking, out of 60 passages)",
        "",
        "| Model | Valid / NLI / Hygiene | Strict Meaning / Prose ≥orig / **Full Quality** | Med edit % | **Held-out Ouroboros** (Hum / mean%) | Smaug / RoBERTa Hum | **Joint Clean + Held-out Ouro Hum** | **Joint Clean + 3-of-3 Hum** |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm in arms:
        m = summary["arms"][arm]["greedy"]
        lines.append(
            f"| {arm} | {m['valid']} / {m['nli_pass']} / {m['hygiene_pass']} | "
            f"{m['strict_meaning_pass']} / {m['blind_prose_tie_or_better']} / **{m['full_quality_pass']}/60** | "
            f"{m['median_wed_pct']}% | **{m['ouroboros_human']}/60** ({m['ouroboros_mean_pct']:.1f}%) | "
            f"{m['smaug_human']} / {m['roberta_human']} | "
            f"**{m['joint_clean_heldout_ouro_human']}/60** | **{m['joint_clean_3of3_human']}/60** |"
        )

    lines.extend([
        "",
        "## 2. Best-of-8 (NLI + hygiene gated, selected by Smaug+RoBERTa only; **Ouroboros 100% held-out**)",
        "",
        "| Model | Valid / NLI / Hygiene | Strict Meaning / Prose ≥orig / **Full Quality** | Med edit % | **Held-out Ouroboros** (Hum / mean%) | Smaug / RoBERTa Hum | **Joint Clean + Held-out Ouro Hum** | **Joint Clean + 3-of-3 Hum** |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for arm in arms:
        m = summary["arms"][arm]["best8"]
        lines.append(
            f"| {arm} | {m['valid']} / {m['nli_pass']} / {m['hygiene_pass']} | "
            f"{m['strict_meaning_pass']} / {m['blind_prose_tie_or_better']} / **{m['full_quality_pass']}/60** | "
            f"{m['median_wed_pct']}% | **{m['ouroboros_human']}/60** ({m['ouroboros_mean_pct']:.1f}%) | "
            f"{m['smaug_human']} / {m['roberta_human']} | "
            f"**{m['joint_clean_heldout_ouro_human']}/60** | **{m['joint_clean_3of3_human']}/60** |"
        )

    if summary["clean_3of3_wins_v2"]:
        lines.extend(["", "## 3. Sample `dpo17b_v2` Joint-Clean 3-of-3 Human wins (passing ALL 3 Gadsby pillars)", ""])
        seen_ids = set()
        shown = 0
        for w in sorted(summary["clean_3of3_wins_v2"], key=lambda x: (x["mode"] != "greedy", x["word_edit_pct"])):
            if w["id"] in seen_ids:
                continue
            seen_ids.add(w["id"])
            shown += 1
            if shown > 6:
                break
            d = w["dets"]
            lines.append(
                f"### {w['mode']} — {w['id']} ({w['source']}, edit={w['word_edit_pct']}%, NLI_min={w['nli_min']}, blind_prose={w['prose']})"
            )
            lines.append(
                f"- **Scores:** Ouroboros {d['ouroboros']['score']*100:.1f}% ({d['ouroboros']['label']}), "
                f"Smaug {d['smaug']['score']*100:.1f}% ({d['smaug']['label']}), "
                f"RoBERTa {d['roberta']['score']*100:.1f}% ({d['roberta']['label']}), "
                f"Desklib {d['desklib']['score']*100:.1f}% ({d['desklib']['label']})"
            )
            lines.append(f"- **Original:** {w['orig_text']}")
            lines.append(f"- **dpo17b_v2 Rewrite:** {w['new_text']}")
            lines.append("")

    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Wrote {OUT_DIR / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
