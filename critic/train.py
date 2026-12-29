"""Audited critic admission, real optimization, and portable local checkpoints."""

import copy
import json
import math
import random
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from critic.model import GadsbyCritic, critic_loss
from critic.windows import collate_windows, make_windows
from data_pipeline.schema import assert_split_isolation, validate_training_sample

INPUT_KEYS = ("input_ids", "attention_mask", "special_tokens_mask", "supervision_mask")


def _positive_int(config, key, default=None):
    value = config.get(key, default)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _loss_weights(config):
    stage = str(config.get("objective_stage", config.get("stage", "stage2")))
    if stage in {"critic", "critic_stage2", "2"}:
        stage = "stage2"
    if stage in {"critic_stage1", "1"}:
        stage = "stage1"
    if stage not in {"stage1", "stage2"}:
        raise ValueError("Critic objective_stage must be stage1 or stage2")
    weights = {"token": float(stage == "stage2"), "segment": 1.0,
               "mixed": float(stage == "stage2"), "humanizer": 1.0}
    overrides = config.get("loss_weights", {})
    if not isinstance(overrides, Mapping) or set(overrides) - set(weights):
        raise ValueError("loss_weights must map recognized critic heads to weights")
    weights.update(overrides)
    for name, value in weights.items():
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} loss weight must be finite and nonnegative")
    if not any(weights.values()):
        raise ValueError("At least one critic objective must have positive weight")
    return stage, weights


def _loss(model, batch, weights):
    outputs = model(**{key: batch[key] for key in INPUT_KEYS})
    return critic_loss(outputs, batch["token_labels"], batch["segment_labels"],
                       batch["mixed_labels"], batch["humanizer_labels"], weights)["total"]


def _save_checkpoint(model, tokenizer, path, metadata):
    if not hasattr(model.backbone, "save_pretrained"):
        raise ValueError("Checkpointing requires a Transformers backbone with save_pretrained")
    path.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(path / "backbone", safe_serialization=True)
    tokenizer.save_pretrained(path / "tokenizer")
    heads = {name: value.detach().cpu().contiguous()
             for name, value in model.state_dict().items() if not name.startswith("backbone.")}
    save_file(heads, str(path / "heads.safetensors"))
    (path / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_critic(checkpoint_dir, *, device: str = "cpu") -> tuple:
    """Restore architecture, weights, tokenizer, and source metadata locally."""
    from transformers import AutoModel, AutoTokenizer

    path = Path(checkpoint_dir)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1 or metadata.get("kind") != "gadsby_critic":
        raise ValueError("Unsupported critic checkpoint metadata")
    backbone = AutoModel.from_pretrained(path / "backbone", local_files_only=True,
                                         trust_remote_code=False, dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True,
                                              trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Critic checkpoint must include a fast tokenizer")
    model = GadsbyCritic(backbone, metadata["hidden_size"], pooling=metadata["pooling"])
    heads = load_file(str(path / "heads.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(heads, strict=False)
    if unexpected or any(not name.startswith("backbone.") for name in missing):
        raise ValueError("Critic checkpoint head parameters do not match its architecture")
    model.model_origin = metadata["model_origin"]
    model.model_reference = metadata.get("model_reference")
    model.model_revision = metadata.get("model_revision")
    model.to(device).eval()
    return model, tokenizer, metadata


def train_critic(model: GadsbyCritic, tokenizer, samples: Sequence[Mapping[str, Any]],
                 config: Mapping[str, Any], output_dir) -> dict:
    """Train with explicitly admitted records and verify the saved predictor.

    Stage 1 uses segment and humanizer objectives. Stage 2 enables all four.
    Explicit loss_weights can adjust either stage; inactive heads are excluded
    from AdamW so weight decay cannot masquerade as an objective update.
    """
    # Admission precedes inspecting the model, creating an optimizer, or writing
    # files. Callers cannot bypass it by skipping the dataset preparation layer.
    lane = config.get("lane")
    mode = config.get("mode", "train")
    for sample in samples:
        validate_training_sample(sample, lane=lane)
        if sample["provenance"]["fixture"] and mode != "smoke":
            raise ValueError(f"record {sample['id']}: fixture records require explicit smoke mode")
    if not samples:
        raise ValueError("Critic training requires at least one admitted sample")
    assert_split_isolation(samples)
    steps = _positive_int(config, "max_steps")
    max_length = _positive_int(config, "max_length")
    batch_size = _positive_int(config, "per_device_train_batch_size", 1)
    accumulation = _positive_int(config, "gradient_accumulation_steps", 1)
    learning_rate = config.get("learning_rate")
    if (not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate)
            or learning_rate <= 0):
        raise ValueError("learning_rate must be positive and finite")
    seed = config.get("seed")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if "device" not in config:
        raise ValueError("device is required")
    device = torch.device(config["device"])
    stage, weights = _loss_weights(config)
    weight_decay = config.get("weight_decay", 0.0)
    max_grad_norm = config.get("max_grad_norm", 1.0)
    for name, value in (("weight_decay", weight_decay), ("max_grad_norm", max_grad_norm)):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not isinstance(model, GadsbyCritic):
        raise TypeError("model must be a GadsbyCritic")
    if not hasattr(model.backbone, "save_pretrained"):
        raise ValueError("Critic training requires a serializable Transformers backbone")
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    window_size = _positive_int(config, "window_size", max_length)
    capacity = window_size - tokenizer.num_special_tokens_to_add(pair=False)
    stride = config.get("stride", max(1, capacity // 2))
    repeat2 = config.get("repeat2", False)
    windows = [window for sample in samples for window in make_windows(
        sample, tokenizer, window_size=window_size, stride=stride, repeat2=repeat2)]
    supervised_windows = [
        window for window in windows
        if (weights["token"] > 0 and any(label != -100 for label in window.token_labels))
        or any(weights[name] > 0 and getattr(window, f"{name}_label") != -100
               for name in ("segment", "mixed", "humanizer"))
    ]
    ignored_window_count = len(windows) - len(supervised_windows)
    windows = supervised_windows
    if not windows:
        raise ValueError("No eligible supervision remains for the active critic objectives")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    padding_side = getattr(tokenizer, "padding_side", "right")

    def batch_for(selected):
        return {key: value.to(device) for key, value in collate_windows(
            selected, pad_id, padding_side=padding_side).items()}

    model.to(device)
    if config.get("gradient_checkpointing", False):
        model.backbone.gradient_checkpointing_enable()
        if hasattr(model.backbone.config, "use_cache"):
            model.backbone.config.use_cache = False
    use_bf16 = bool(config.get("bf16", False))
    if use_bf16 and device.type not in {"cpu", "cuda"}:
        raise ValueError("bf16 autocast is supported only for cpu or cuda")

    def precision():
        return torch.autocast(device.type, dtype=torch.bfloat16) if use_bf16 else nullcontext()

    active = {f"{name}_head" for name, weight in weights.items() if weight > 0}
    if any(weights[name] > 0 for name in ("token", "segment", "mixed")):
        active.add("backbone")
    parameters = [(name, p) for name, p in model.named_parameters()
                  if p.requires_grad and name.split(".")[0] in active]
    before = {name: p.detach().cpu().clone() for name, p in parameters}
    optimizer = torch.optim.AdamW([p for _, p in parameters], lr=learning_rate,
                                  weight_decay=weight_decay, foreach=False)
    evaluation_batch = batch_for(windows[:batch_size])
    model.eval()
    with torch.no_grad(), precision():
        initial_loss = float(_loss(model, evaluation_batch, weights))
    if not math.isfinite(initial_loss):
        raise ValueError("Initial critic loss is not finite")
    generator = torch.Generator().manual_seed(seed)
    order, cursor = torch.randperm(len(windows), generator=generator).tolist(), 0
    loss_history = []
    finite_gradients = True
    for _ in range(steps):
        model.train()
        model.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _microbatch in range(accumulation):
            if cursor >= len(order):
                order, cursor = torch.randperm(len(windows), generator=generator).tolist(), 0
            selected = [windows[index] for index in order[cursor:cursor + batch_size]]
            cursor += len(selected)
            with precision():
                loss = _loss(model, batch_for(selected), weights)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite critic training loss")
            step_loss += float(loss.detach()) / accumulation
            (loss / accumulation).backward()
        gradients = [p.grad for _, p in parameters if p.grad is not None]
        finite_gradients = bool(gradients) and all(torch.isfinite(grad).all() for grad in gradients)
        if not finite_gradients:
            raise ValueError("Critic gradients are missing or nonfinite")
        if max_grad_norm:
            torch.nn.utils.clip_grad_norm_([p for _, p in parameters], max_grad_norm,
                                           error_if_nonfinite=True)
        optimizer.step()
        if not all(torch.isfinite(p).all() for _, p in parameters):
            raise ValueError("Critic update produced nonfinite parameters")
        loss_history.append(step_loss)
    changed = any(not torch.equal(before[name], p.detach().cpu()) for name, p in parameters)
    del before
    model.zero_grad(set_to_none=True)
    del optimizer
    if not changed:
        raise ValueError("Critic optimization produced no observed parameter change")
    model.eval()
    with torch.no_grad(), precision():
        final_loss = float(_loss(model, evaluation_batch, weights))
    if not math.isfinite(final_loss):
        raise ValueError("Final critic loss is not finite")
    output_path = Path(output_dir).resolve()
    metadata = {
        "format_version": 1, "kind": "gadsby_critic", "hidden_size": model.hidden_size,
        "pooling": model.pooling, "lane": lane, "mode": mode,
        "objective_stage": stage, "loss_weights": weights, "config": copy.deepcopy(dict(config)),
        "model_origin": model.model_origin, "model_reference": model.model_reference,
        "model_revision": model.model_revision,
        "tokenizer_reference": getattr(tokenizer, "name_or_path", None),
        "tokenizer_revision": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "window_size": window_size, "stride": stride, "repeat2": repeat2,
        "data_ids": [sample["id"] for sample in samples],
        "admission": [{key: copy.deepcopy(sample[key])
                       for key in ("id", "source_id", "group_id", "split", "provenance")}
                      for sample in samples],
        "probabilities_calibrated": False,
    }
    _save_checkpoint(model, tokenizer, output_path, metadata)
    reloaded, loaded_tokenizer, _ = load_critic(output_path, device=str(device))
    # Compare every head's raw output on the same fixed batch, not rounded scores.
    with torch.inference_mode():
        expected = model(**{key: evaluation_batch[key] for key in INPUT_KEYS})
        actual = reloaded(**{key: evaluation_batch[key] for key in INPUT_KEYS})
    errors = {key: float((expected[key] - actual[key]).abs().max()) for key in expected}
    if any(not torch.allclose(expected[key], actual[key], atol=1e-6, rtol=1e-5)
           for key in expected):
        raise RuntimeError("Reloaded critic does not reproduce saved model logits")
    tokenization_equal = tokenizer(samples[0]["text"])["input_ids"] == loaded_tokenizer(
        samples[0]["text"])["input_ids"]
    if not tokenization_equal:
        raise RuntimeError("Reloaded tokenizer does not reproduce source token IDs")
    del reloaded
    report = {
        "stage": "critic", "objective_stage": stage, "steps": steps,
        "initial_loss": initial_loss, "final_loss": final_loss, "loss_history": loss_history,
        "finite_gradients": finite_gradients, "parameters_changed": changed,
        "checkpoint_dir": str(output_path), "reloaded": True, "seed": seed,
        "data_ids": metadata["data_ids"], "model_origin": metadata["model_origin"],
        "model_reference": metadata["model_reference"], "model_revision": metadata["model_revision"],
        "lane": lane, "mode": mode, "loss_weights": weights,
        "window_count": len(windows), "ignored_window_count": ignored_window_count,
        "reload_max_abs_error": errors,
        "tokenizer_reloaded_equal": tokenization_equal,
    }
    (output_path / "training_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
