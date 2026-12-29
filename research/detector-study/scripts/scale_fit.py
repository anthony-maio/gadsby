"""Continue the pilot adapter on Colab with four DPO pairs per update."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import peft
import torch
import torch.nn.functional as F
import transformers
from scale_common import EXAMPLES, PROMPT, messages
from sentence_setup import MODEL, REV

PARENT = Path("parent")
EXPECTED = "b9282a13f3949d79734935e9e7521784e37c9c4121c31042fb5a0f4e25c9f793"
SEED = 171256
BETA = 0.1
LR = 1e-5
EPOCHS = 2
BATCH = 4


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_config(path):
    cfg = json.loads((path / "adapter_config.json").read_bytes())
    if cfg["base_model_name_or_path"] != MODEL or cfg["revision"] != REV or cfg["r"] != 16:
        raise ValueError(f"Unexpected adapter configuration in {path}")


def encode(tok, row):
    prompt = tok.apply_chat_template(
        messages(row, 1), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prefix = tok.encode(prompt, add_special_tokens=False)
    answers = [tok.encode(row[k], add_special_tokens=False) for k in ("chosen", "rejected")]
    if answers[0] == answers[1] or any(not a or tok.eos_token_id in a for a in answers):
        raise ValueError(f"Invalid alternatives for {row['key']}")
    return prefix, answers


def pack(pairs, indices, eos, device):
    # The first completion token is predicted at the last prompt position.
    # Compute vocabulary logits only from the earliest such position onward.
    start = min(len(pairs[i][0]) for i in indices) - 1
    end = max(len(pairs[i][0]) + max(map(len, pairs[i][1])) for i in indices)
    x, y = [], []
    for i in indices:
        prompt, answers = pairs[i]
        for a in answers:
            pad = end - len(prompt) - len(a)
            # Causal attention cannot see future right padding. Ignore its targets.
            x.append(prompt + a + [0] * pad)
            y.append([-100] * (len(prompt) - 1 - start) + a + [eos] + [-100] * pad)
    return tuple(torch.tensor(v, dtype=torch.long, device=device) for v in (indices, x, y))


def batches(pairs, eos, device):
    # Keep lengths close and batch shapes identical for reference and policy.
    ids = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
    return [pack(pairs, ids[k : k + BATCH], eos, device) for k in range(0, len(ids), BATCH)]


def logps(model, group):
    _, x, y = group
    logits = model(input_ids=x, use_cache=False, logits_to_keep=y.size(1)).logits
    nll = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none")
    return -nll.view_as(y).sum(dim=1).view(-1, 2)


@torch.no_grad()
def score(model, groups):
    model.eval()
    n = sum(len(g[0]) for g in groups)
    values = torch.empty((n, 2), dtype=torch.float32, device=groups[0][0].device)
    for group in groups:
        values.index_copy_(0, group[0], logps(model, group))
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite completion log probability")
    return values


def margin(policy, reference):
    relative = policy - reference
    return BETA * (relative[:, 0] - relative[:, 1])


def checkpoint(model, path):
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = REV
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    verify_config(path)
    return sha(path / "adapter_model.safetensors")


def fit(model, groups, reference, out, meta):
    params = [p for p in model.parameters() if p.requires_grad]
    if any(p.dtype != torch.float32 for p in params):
        raise ValueError("Expected fp32 adapter parameters")
    model.train()
    if meta["checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(params, lr=meta["lr"], weight_decay=0.0, fused=True)
    rng = random.Random(SEED)
    order = list(range(len(groups)))
    step = 0
    with (out / "steps.jsonl").open("x") as log:
        for epoch in range(1, meta["epochs"] + 1):
            rng.shuffle(order)
            total = 0.0
            for i in order:
                step += 1
                group = groups[i]
                optimizer.zero_grad(set_to_none=True)
                m = margin(logps(model, group), reference.index_select(0, group[0]))
                loss = -F.logsigmoid(m).mean()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                record = {
                    "epoch": epoch,
                    "step": step,
                    "pairs": len(group[0]),
                    "loss": loss.item(),
                    "mean_margin": m.detach().mean().item(),
                    "grad": norm.item(),
                }
                total += record["loss"] * record["pairs"]
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
                if step == 1 or step % 10 == 0:
                    print(record, flush=True)
            dest = out / ("adapter" if epoch == meta["epochs"] else f"epoch{epoch}")
            snap = {
                "epoch": epoch,
                "steps": step,
                "path": dest.name,
                "adapter_sha256": checkpoint(model, dest),
                "mean_online_loss": total / len(reference),
            }
            meta["checkpoints"].append(snap)
            print("Saved", snap, flush=True)
            if epoch == 1 and meta["epochs"] > 1:
                (out / "epoch1.json").write_text(
                    json.dumps(
                        {**meta, "steps": step, "adapter_sha256": snap["adapter_sha256"]}, indent=2
                    )
                    + "\n"
                )
    meta.update(steps=step, adapter_sha256=snap["adapter_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--fidelity", action="store_true", help="One small update with verified meaning errors"
    )
    args = parser.parse_args()
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Expected an empty output directory at {out}")
    data = args.pairs.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not rows:
        raise ValueError("No pairs to train on")
    if args.fidelity:
        if not (len(rows) == len({r["group_id"] for r in rows}) <= 64):
            raise ValueError("Expected up to 64 distinct groups")
        if any(
            r["positive_votes"] != "PPPP"
            or r["negative_votes"] != "MMM"
            or not r["error"]
            or r["split"] != "train"
            for r in rows
        ):
            raise ValueError("Expected independently confirmed meaning errors")
    started = time.monotonic()
    verify_config(PARENT)
    if sha(PARENT / "adapter_model.safetensors") != EXPECTED:
        raise ValueError("Unexpected pilot weights")
    # The pinned snapshot in ./qwen comes from sentence_setup.py.
    transformers.set_seed(SEED)
    tok = transformers.AutoTokenizer.from_pretrained("./qwen", local_files_only=True)
    pairs = [encode(tok, row) for row in rows]
    base = transformers.AutoModelForCausalLM.from_pretrained(
        "./qwen", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    model = peft.PeftModel.from_pretrained(base, str(PARENT), is_trainable=True)
    model.config.use_cache = False
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    count = sum(p.numel() for p in trainable.values())
    if count != 6_422_528 or any("lora_" not in name for name in trainable):
        raise ValueError("Expected only the pilot LoRA to be trainable")
    groups = batches(pairs, tok.eos_token_id, model.device)
    max_tokens = max(g[1].numel() for g in groups)
    meta = {
        "model": MODEL,
        "revision": REV,
        "parent_sha256": EXPECTED,
        "pairs_sha256": hashlib.sha256(data).hexdigest(),
        "pairs": len(rows),
        "prompt": PROMPT,
        "examples": EXAMPLES,
        "seed": SEED,
        "loss": "sigmoid DPO, summed answer and EOS log probabilities",
        "beta": BETA,
        "lr": 3e-6 if args.fidelity else LR,
        "epochs": 1 if args.fidelity else EPOCHS,
        "pairs_per_update": BATCH,
        "trainable": count,
        "max_batch_tokens": max_tokens,
        "checkpointing": max_tokens > 3200 or torch.cuda.mem_get_info()[0] < 16 * 1024**3,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "device": torch.cuda.get_device_name(),
        "checkpoints": [],
    }
    out.mkdir(parents=True, exist_ok=True)
    print(
        "Caching reference",
        len(rows),
        "pairs, max batch",
        max_tokens,
        "tokens, checkpointing",
        meta["checkpointing"],
        flush=True,
    )
    reference = score(model, groups)
    fit(model, groups, reference, out, meta)
    final = score(model, groups)
    margins = margin(final, reference).cpu()
    values = torch.cat((reference, final), dim=1).cpu().tolist()
    with (out / "margins.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            record = {
                "key": row["key"],
                "reference_chosen": values[i][0],
                "reference_rejected": values[i][1],
                "final_chosen": values[i][2],
                "final_rejected": values[i][3],
                "dpo_margin": margins[i].item(),
            }
            print(json.dumps(record, allow_nan=False), file=f)
    meta.update(
        train_positive_margins=(margins > 0).sum().item(),
        train_mean_margin=margins.mean().item(),
        train_final_loss=-F.logsigmoid(margins).mean().item(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic() - started,
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print("DONE", meta["adapter_sha256"], meta["train_mean_margin"], flush=True)


if __name__ == "__main__":
    main()
