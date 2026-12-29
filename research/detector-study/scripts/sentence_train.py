"""One bounded SFT run, then identical greedy decoding with and without saved LoRA."""

import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import zipfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import peft
import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from sentence_setup import MODEL, REV
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 71217
INSTRUCTION = (
    "Lightly copyedit only the sentence between <edit> and </edit>. "
    "Use the surrounding paragraph for context. Improve clarity and natural phrasing where useful. "
    "Preserve the author's voice, meaning, facts, numbers, uncertainty and direct quotations. "
    "Return only the replacement sentence without tags or explanations. "
    "Return KEEP if the sentence already works."
)
D = Path("result")
D.mkdir(exist_ok=True)
start = time.monotonic()
rng = random.Random(SEED)
transformers.set_seed(SEED)
bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
dtype = torch.bfloat16 if bf16 else torch.float16
tok = AutoTokenizer.from_pretrained("qwen", local_files_only=True, padding_side="left")
PAD = tok.pad_token_id
EOS = tok.eos_token_id


def encode(row):
    text = tok.apply_chat_template(
        [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": row["marked"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(text, add_special_tokens=False)
    answer = tok.encode(row["target"], add_special_tokens=False) + [EOS] if "target" in row else []
    assert len(ids) + max(len(answer), 96) <= 1280 and len(answer) <= 96
    return (ids, answer, row.get("key"))


def load(name):
    return [encode(json.loads(line)) for line in Path(name).read_text().splitlines()]


def batch(data):
    size = max(len(r[0]) for r in data)
    out = max(len(r[1]) for r in data)
    x, y, m = [], [], []
    for ids, answer, _ in data:
        left, right = size - len(ids), out - len(answer)
        x.append([PAD] * left + ids + answer + [PAD] * right)
        m.append([0] * left + [1] * (len(ids) + len(answer)) + [0] * right)
        y.append(answer + [-100] * right)
    return [torch.tensor(t, dtype=torch.long, device="cuda") for t in (x, m, y)]


def backbone():
    return AutoModelForCausalLM.from_pretrained(
        "qwen", local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")


@torch.inference_mode()
def evaluate(model, arm, rows):
    model.eval()
    model.config.use_cache = True
    with (D / f"{arm}.jsonl").open("x") as f:
        for i in range(0, len(rows), 8):
            chunk = rows[i : i + 8]
            ids, attn, _ = batch(chunk)
            reply = model.generate(
                input_ids=ids,
                attention_mask=attn,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                max_new_tokens=96,
                pad_token_id=PAD,
                eos_token_id=EOS,
            )
            for (_, _, key), tokens in zip(chunk, reply[:, ids.shape[1] :].tolist(), strict=True):
                ended = EOS in tokens
                if ended:
                    tokens = tokens[: tokens.index(EOS)]
                text = tok.decode(tokens, skip_special_tokens=False)
                f.write(
                    json.dumps({"key": key, "raw": text, "ended": ended, "tokens": len(tokens)})
                    + "\n"
                )
            f.flush()
            print(arm, i + len(chunk), int(time.monotonic() - start), flush=True)


def train(rows, parent=None, peak_lr=1e-4):
    model = backbone()
    model.config.use_cache = False
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
    )
    if parent is None:
        model = get_peft_model(model, config)
    else:
        model = PeftModel.from_pretrained(model, parent, is_trainable=True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params)
    micro = 2 if not bf16 else 4
    steps = min(150, 2 * math.ceil(len(rows) / 8))
    optimizer = torch.optim.AdamW(params, lr=peak_lr, weight_decay=0.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16, init_scale=128)
    meta["trainable"] = sum(p.numel() for p in params)
    print("Training", meta, flush=True)
    step = 0
    with (D / "loss.jsonl").open("x") as f:
        for epoch in range(2):
            order = sorted(rows, key=lambda r: len(r[0]) + len(r[1]) + rng.uniform(-32, 32))
            groups = [order[i : i + 8] for i in range(0, len(order), 8)]
            rng.shuffle(groups)
            for group in groups:
                if step >= steps:
                    break
                lr = (
                    peak_lr
                    * min((step + 1) / 5, 1)
                    * (0.15 + 0.85 * (1 + math.cos(math.pi * step / steps)) / 2)
                )
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                running = 0
                n = sum(len(r[1]) for r in group)
                for offset in range(0, len(group), micro):
                    x, m, y = batch(group[offset : offset + micro])
                    width = y.shape[1]
                    # Predict the completion and its EOS only. The entire prompt is masked.
                    pos = (m.cumsum(1) - 1).clamp(min=0)
                    with torch.autocast("cuda", dtype=dtype):
                        logits = model(
                            input_ids=x[:, :-1],
                            attention_mask=m[:, :-1],
                            position_ids=pos[:, :-1],
                            use_cache=False,
                            logits_to_keep=width,
                        ).logits
                        loss = (
                            torch.nn.functional.cross_entropy(
                                logits.float().flatten(0, 1),
                                y.flatten(),
                                ignore_index=-100,
                                reduction="sum",
                            )
                            / n
                        )
                    if not torch.isfinite(loss):
                        raise ValueError("non-finite training loss")
                    scaler.scale(loss).backward()
                    running += float(loss.detach())
                    del loss, logits
                scaler.unscale_(optimizer)
                grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                oldscale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                step += 1
                record = {
                    "step": step,
                    "epoch": epoch + 1,
                    "loss": running,
                    "tokens": n,
                    "lr": lr,
                    "grad": grad if math.isfinite(grad) else None,
                    "skipped": scaler.get_scale() < oldscale,
                    "elapsed": int(time.monotonic() - start),
                }
                f.write(json.dumps(record) + "\n")
                f.flush()
                if step % 5 == 0 or step == 1:
                    print(record, flush=True)
            model.save_pretrained(D / "adapter", safe_serialization=True)
    assert any(
        "lora_B" in k and bool(p.detach().abs().max() > 0) for k, p in model.named_parameters()
    )
    meta["steps"] = step
    meta["microbatch"] = micro
    print("Saved", step, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--round-two"]):
        raise SystemExit("Expected no arguments or --round-two")
    resume = bool(sys.argv[1:])
    training = load("train.jsonl")
    evaluation = sorted(load("eval.jsonl"), key=lambda r: len(r[0]))
    if resume:
        assert len(training) == 428 and 32 < len(evaluation) <= 87
        with zipfile.ZipFile("prior.zip") as bundle:
            for name in ["adapter_config.json", "adapter_model.safetensors"]:
                bundle.extract(name, "prior")
        parent_hash = hashlib.sha256(
            Path("prior/adapter_model.safetensors").read_bytes()
        ).hexdigest()
        assert parent_hash == "93ee63f0f955149a81bd6b79585ea23e75d47ccd99b2cc2b5f2bf16e7f173e25"
        config = json.loads(Path("prior/adapter_config.json").read_text())
        assert config["base_model_name_or_path"] == MODEL and config["revision"] == REV
    else:
        assert len(training) == 305 and len(evaluation) == 64
    meta = {
        "model": MODEL,
        "revision": REV,
        "instruction": INSTRUCTION,
        "device": torch.cuda.get_device_name(),
        "dtype": str(dtype),
        "torch": torch.__version__,
        "peft": peft.__version__,
        "transformers": transformers.__version__,
        "seed": SEED,
        "train": len(training),
        "eval": len(evaluation),
        "max_prompt": max(len(r[0]) for r in training + evaluation),
        "train_hash": hashlib.sha256(Path("train.jsonl").read_bytes()).hexdigest(),
        "eval_hash": hashlib.sha256(Path("eval.jsonl").read_bytes()).hexdigest(),
    }
    if resume:
        meta.update(parent_hash=parent_hash, peak_lr=5e-5)
        assert (
            meta["train_hash"] == "f7ceb3cd1dc74d820e857fec502d326b490f5476967965883243da0fd2a8d0e6"
        )
        train(training, parent="prior", peak_lr=meta["peak_lr"])
    else:
        train(training)
    gc.collect()
    torch.cuda.empty_cache()
    base = backbone()
    evaluate(base, "base", evaluation)
    tuned = PeftModel.from_pretrained(base, str(D / "adapter"), is_trainable=False)
    evaluate(tuned, "lora", evaluation)
    if resume:
        tuned.load_adapter("prior", adapter_name="previous", is_trainable=False)
        tuned.set_adapter("previous")
        assert tuned.active_adapters == ["previous"]
        evaluate(tuned, "prior", evaluation)
    meta["peak_bytes"] = torch.cuda.max_memory_allocated()
    meta["seconds"] = time.monotonic() - start
    (D / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("DONE", meta, flush=True)
