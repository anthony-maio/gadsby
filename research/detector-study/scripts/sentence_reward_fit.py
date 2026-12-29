"""Offline DPO for paired rewrites from the frozen round 2 sentence editor."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import peft
import torch
import torch.nn.functional as F
import transformers
from sentence_forced import ADAPTER, EXAMPLES, EXPECTED, PROMPT, messages
from sentence_setup import MODEL, REV

SEED = 171256
BETA = 0.1
LR = 1e-5
EPOCHS = 2
ACCUMULATE = 4


def encode(tok, row):
    prompt = tok.apply_chat_template(
        messages(row, 1), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prefix = tok.encode(prompt, add_special_tokens=False)
    answers = [tok.encode(row[k], add_special_tokens=False) for k in ("chosen", "rejected")]
    if answers[0] == answers[1] or any(not a or tok.eos_token_id in a for a in answers):
        raise ValueError(f"Invalid alternatives for {row['key']}")
    # The final prompt token predicts the first answer token. EOS is a target.
    width = max(map(len, answers))
    x, y, mask = [], [], []
    for answer in answers:
        pad = width - len(answer)
        x.append(prefix + answer + [tok.pad_token_id] * pad)
        y.append(answer + [tok.eos_token_id] + [-100] * pad)
        mask.append([1] * (len(prefix) + len(answer)) + [0] * pad)
    return tuple(torch.tensor(v, dtype=torch.long) for v in (x, y, mask))


def logps(model, pair):
    x, y, mask = (v.to(model.device) for v in pair)
    logits = model(
        input_ids=x, attention_mask=mask, use_cache=False, logits_to_keep=y.size(1)
    ).logits
    nll = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none")
    return -nll.view_as(y).sum(dim=1)


@torch.no_grad()
def score(model, pairs):
    model.eval()
    values = torch.stack([logps(model, pair).cpu() for pair in pairs])
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite completion log probability")
    return values


def margin(policy, reference):
    relative = policy - reference
    return BETA * (relative[..., 0] - relative[..., 1])


def fit(model, pairs, reference, out):
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    if any(p.dtype != torch.float32 for p in params):
        raise ValueError("Expected fp32 adapter parameters")
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, fused=True)
    rng = random.Random(SEED)
    order = list(range(len(pairs)))
    step = 0
    with (out / "steps.jsonl").open("x") as log:
        for epoch in range(1, EPOCHS + 1):
            rng.shuffle(order)
            for offset in range(0, len(order), ACCUMULATE):
                group = order[offset : offset + ACCUMULATE]
                step += 1
                optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for i in group:
                    reward = margin(logps(model, pairs[i]), reference[i].to(model.device))
                    loss = -F.logsigmoid(reward) / len(group)
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite DPO loss")
                    loss.backward()
                    total += loss.detach().item()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                record = {
                    "epoch": epoch,
                    "step": step,
                    "pairs": len(group),
                    "loss": total,
                    "grad": norm.item(),
                }
                print(json.dumps(record), file=log, flush=True)
                print(record, flush=True)
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Expected an empty output directory at {out}")
    data = args.pairs.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not rows:
        raise ValueError("No pairs to train on")
    started = time.monotonic()
    parent = hashlib.sha256((ADAPTER / "adapter_model.safetensors").read_bytes()).hexdigest()
    cfg = json.loads((ADAPTER / "adapter_config.json").read_bytes())
    if parent != EXPECTED or cfg["base_model_name_or_path"] != MODEL or cfg["revision"] != REV:
        raise ValueError("Unexpected parent checkpoint")
    transformers.set_seed(SEED)
    tok = transformers.AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    pairs = [encode(tok, row) for row in rows]
    base = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    model = peft.PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=True)
    model.config.use_cache = False
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    count = sum(p.numel() for p in trainable.values())
    if count != 6_422_528 or any("lora_" not in name for name in trainable):
        raise ValueError("Expected only the round 2 rank 16 LoRA to be trainable")
    out.mkdir(parents=True, exist_ok=True)
    print("Caching reference scores for", len(pairs), "pairs", flush=True)
    reference = score(model, pairs)
    steps = fit(model, pairs, reference, out)
    final = score(model, pairs)
    margins = margin(final, reference)
    with (out / "margins.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            record = {
                "key": row["key"],
                "reference_chosen": reference[i, 0].item(),
                "reference_rejected": reference[i, 1].item(),
                "final_chosen": final[i, 0].item(),
                "final_rejected": final[i, 1].item(),
                "dpo_margin": margins[i].item(),
            }
            print(json.dumps(record), file=f)
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = REV
    adapter = out / "adapter"
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    saved = json.loads((adapter / "adapter_config.json").read_bytes())
    if saved["base_model_name_or_path"] != MODEL or saved["revision"] != REV:
        raise ValueError("Saved adapter is missing the pinned base revision")
    result = {
        "model": MODEL,
        "revision": REV,
        "parent_sha256": parent,
        "adapter_sha256": hashlib.sha256(
            (adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest(),
        "pairs_sha256": hashlib.sha256(data).hexdigest(),
        "pairs": len(rows),
        "prompt": PROMPT,
        "examples": EXAMPLES,
        "seed": SEED,
        "loss": "sigmoid DPO, summed answer and EOS log probabilities",
        "beta": BETA,
        "lr": LR,
        "epochs": EPOCHS,
        "steps": steps,
        "pairs_per_update": ACCUMULATE,
        "trainable": count,
        "train_positive_margins": (margins > 0).sum().item(),
        "train_mean_margin": margins.mean().item(),
        "train_final_loss": -F.logsigmoid(margins).mean().item(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "device": torch.cuda.get_device_name(),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "seconds": time.monotonic() - started,
    }
    (out / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print("DONE", result["adapter_sha256"], result["train_mean_margin"], flush=True)


if __name__ == "__main__":
    main()
