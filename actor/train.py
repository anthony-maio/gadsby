"""Validated entry points for the installed TRL SFT, DPO, and GRPO trainers."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, TrainerCallback, set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from data_pipeline.schema import validate_training_provenance

from .data import facts_present
from .initialization import authenticate_base_artifacts, verify_fresh_base_model
from .rewards import RewriteReward


def _admit(records, config, stage):
    if not records:
        raise ValueError("actor training requires at least one record")
    ids = set()
    for row in records:
        record_id = row.get("id", "<missing-id>") if isinstance(row, Mapping) else "<missing-id>"

        def fail(reason, record_id=record_id):
            raise ValueError(f"record {record_id}: {reason}")

        if not isinstance(row, Mapping):
            fail("actor record must be a mapping")
        for field in ("id", "source_id", "group_id", "source", "prompt"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                fail(f"{field} must be a nonempty string")
        if record_id in ids:
            fail("duplicate record ID")
        ids.add(record_id)
        if row.get("split") != "train" or row.get("original_split", "train") != "train":
            fail("training accepts only the train split without relabeled held-out records")
        if config.get("lane") not in ("baseline", "research") or row.get("lane") != config["lane"]:
            fail("record lane does not match the required training lane")
        validate_training_provenance(
            row.get("provenance"), lane=config["lane"], sample_id=record_id
        )
        if row["provenance"]["fixture"] and config.get("mode", "train") != "smoke":
            fail("fixture records require explicit smoke mode")
        facts = row.get("required_facts")
        if not isinstance(facts, list) or any(
            not isinstance(fact, str) or not fact.strip() for fact in facts
        ):
            fail("required_facts must be a list of nonempty strings")
        if not facts_present(row["source"], facts):
            fail("required facts are absent from source")
        candidates = (
            ("target",) if stage == "sft" else ("chosen", "rejected") if stage == "dpo" else ()
        )
        for field in candidates:
            if not isinstance(row.get(field), str) or not row[field].strip():
                fail(f"{field} must be nonempty text")
            if not facts_present(row[field], facts):
                fail(f"{field} is missing required facts")
        if stage == "sft":
            if "editor_protocol" in config or "inverse_admission" in config:
                fail("editor SFT admission requires a verified positive proof")
            if not row["provenance"]["fixture"] and row["target"] != row["source"]:
                fail("changed nonfixture SFT targets require verified admission")
        if stage == "dpo":
            if row["chosen"] == row["rejected"]:
                fail("preference candidates must differ")
            if (
                not isinstance(row.get("preference_method"), str)
                or not row["preference_method"].strip()
            ):
                fail("preference_method must describe the preference evidence")
            if not row["provenance"]["fixture"] and (
                not isinstance(row.get("review_evidence"), str)
                or not row["review_evidence"].strip()
            ):
                fail("real DPO preferences require explicit review_evidence")
        try:
            json.dumps(dict(row), allow_nan=False)
        except (TypeError, ValueError) as exc:
            fail(f"record must be finite JSON-compatible data: {exc}")


def _validate_config(config, stage):
    for key in ("max_steps", "max_length", "seed"):
        if type(config.get(key)) is not int or config[key] < (0 if key == "seed" else 1):
            raise ValueError(
                f"{key} must be a {'nonnegative' if key == 'seed' else 'positive'} integer"
            )
    rate = config.get("learning_rate")
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not math.isfinite(rate)
        or rate <= 0
    ):
        raise ValueError("learning_rate must be positive and finite")
    if config.get("device") not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if config.get("mode", "train") not in ("train", "smoke"):
        raise ValueError("mode must be train or smoke")
    for key in ("per_device_train_batch_size", "gradient_accumulation_steps"):
        if type(config.get(key, 1)) is not int or config.get(key, 1) <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if stage == "sft" and "training_limits" in config:
        limits = config["training_limits"]
        if not isinstance(limits, Mapping):
            raise TypeError("training_limits must be a mapping")
        for key, ceiling in (("max_data_passes", 3), ("max_optimizer_updates", 500)):
            if type(limits.get(key)) is not int or not 1 <= limits[key] <= ceiling:
                raise ValueError(f"training_limits.{key} must be an integer from 1 to {ceiling}")
    if stage == "grpo":
        if config.get("num_generations") != 6:
            raise ValueError("GRPO requires num_generations=6")
        if type(config.get("max_new_tokens")) is not int or config["max_new_tokens"] <= 0:
            raise ValueError("GRPO max_new_tokens must be a positive integer")
        batch = config.get("per_device_train_batch_size", 1) * config.get(
            "gradient_accumulation_steps", 1
        )
        if batch % 6:
            raise ValueError("GRPO batch size times accumulation must be divisible by six")
        generation_kwargs = config.get("generation_kwargs", {})
        if not isinstance(generation_kwargs, Mapping):
            raise TypeError("generation_kwargs must be a mapping")
        forbidden = {"max_new_tokens", "max_length", "num_return_sequences", "num_beams"}
        if forbidden.intersection(generation_kwargs):
            raise ValueError(
                "generation_kwargs cannot override validated lengths or generation group size"
            )


def _check_lengths(model, tokenizer, records, config, stage):
    if model is None or tokenizer is None:
        raise ValueError("model and tokenizer are required after record admission")
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("actor tokenizer needs explicit EOS and padding tokens")
    model.config.gadsby_model_origin = _model_origin(model, config)
    limit = config["max_length"]
    position_limit = getattr(model.config, "max_position_embeddings", None)
    if position_limit is not None:
        limit = min(limit, position_limit)
    for row in records:
        candidates = (
            ("target",) if stage == "sft" else ("chosen", "rejected") if stage == "dpo" else ()
        )
        texts = [row["prompt"]]
        for field in candidates:
            candidate = row[field]
            if not candidate.endswith(tokenizer.eos_token):
                candidate += tokenizer.eos_token
            texts.append(row["prompt"] + candidate)
        for text in texts:
            size = len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
            if stage == "grpo":
                size += config["max_new_tokens"]
            if size > limit:
                raise ValueError(
                    f"record {row['id']}: token length {size} exceeds limit {limit}; truncation forbidden"
                )


def _args(config, output_dir):
    return {
        "output_dir": str(output_dir),
        "max_steps": config["max_steps"],
        "learning_rate": config["learning_rate"],
        "seed": config["seed"],
        "data_seed": config["seed"],
        "use_cpu": config["device"] == "cpu",
        "per_device_train_batch_size": config.get("per_device_train_batch_size", 1),
        "gradient_accumulation_steps": config.get("gradient_accumulation_steps", 1),
        "bf16": bool(config.get("bf16", False)),
        "fp16": bool(config.get("fp16", False)),
        "optim": "adamw_torch",
        "activation_checkpointing": config.get("gradient_checkpointing", False),
        "report_to": "none",
        "save_strategy": "no",
        "logging_steps": 1,
        "logging_nan_inf_filter": False,
        "disable_tqdm": True,
        "dataloader_pin_memory": config["device"] != "cpu",
        "pad_to_multiple_of": None,
        "remove_unused_columns": False,
    }


def _peft(config):
    options = config.get("peft")
    if not options:
        return None
    if not isinstance(options, Mapping):
        raise TypeError("peft must be a LoRA configuration mapping")
    from peft import LoraConfig

    return LoraConfig(**({"task_type": "CAUSAL_LM"} | dict(options)))


def _model_origin(model, config):
    saved_origin = getattr(model.config, "gadsby_model_origin", None)
    origins = [
        value
        for value in (
            config.get("model_origin"),
            saved_origin,
            getattr(model, "model_origin", None),
        )
        if value is not None
    ]
    origin = origins[0] if origins else None
    if any(value != origin for value in origins):
        raise ValueError("configured and checkpoint model_origin metadata disagree")
    revision = getattr(model.config, "_commit_hash", None)
    name = getattr(model.config, "_name_or_path", "")
    if origin is None:
        if revision:
            origin = f"{name}@{revision}"
        elif not name:
            origin = "random"
        else:
            raise ValueError(
                "a pretrained or local model needs explicit pinned model_origin metadata"
            )
    if not isinstance(origin, str) or not origin.strip():
        raise ValueError(
            "model_origin must identify random initialization or a pinned pretrained revision"
        )
    if origin != "random" and not re.fullmatch(r"[^@\s]+@[0-9a-fA-F]{40}", origin):
        raise ValueError(
            "pretrained model_origin must include its pinned 40-character revision after @"
        )
    if origin == "random" and (revision or (name and saved_origin != "random")):
        raise ValueError("a pretrained or unverified local model cannot be labeled random")
    if revision and origin.rsplit("@", 1)[-1] != revision:
        raise ValueError("model_origin revision differs from the loaded pretrained model revision")
    return origin


def _fingerprints(model):
    return {
        name: hashlib.sha256(
            parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        for name, parameter in model.named_parameters()
    }


class _GradientObserver(TrainerCallback):
    def __init__(self):
        self.observations = 0
        self.finite = True
        self.nonzero = False

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not gradients:
            raise RuntimeError("optimizer step had no actor gradients")
        self.observations += 1
        self.finite = self.finite and all(bool(torch.isfinite(g).all()) for g in gradients)
        self.nonzero = self.nonzero or any(bool(torch.count_nonzero(g)) for g in gradients)
        if not self.finite:
            raise FloatingPointError("nonfinite actor gradients")


class _ObservedLoss:
    """Retain actual loss values from backward passes, without substituting metrics."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        loss = result[0] if return_outputs else result
        if model.training and torch.is_grad_enabled():
            value = float(loss.detach().cpu())
            if not math.isfinite(value):
                raise FloatingPointError("nonfinite actor training loss")
            if not hasattr(self, "observed_losses"):
                self.observed_losses = []
            self.observed_losses.append(value)
        return result


class _SFT(_ObservedLoss, SFTTrainer):
    pass


class _LimitedSFT(_SFT):
    """Bound native epochs and updates; retain counts of actual model/optimizer work."""

    def __init__(self, *args, limits, record_count, requested_steps, **kwargs):
        model = kwargs.get("model", args[0] if args else None)
        self._check_device_placement(model)
        self.limits = dict(limits)
        self.example_budget = record_count * limits["max_data_passes"]
        self.update_budget = min(requested_steps, limits["max_optimizer_updates"])
        self.requested_steps = requested_steps
        self.data_examples_seen = 0
        self.optimizer_updates = 0
        self.limit_hooks = []
        super().__init__(*args, **kwargs)
        if self.args.world_size != 1 or self.args.n_gpu > 1 or self.is_model_parallel:
            raise ValueError("SFT training_limits currently require one training process and device")
        self.limit_hooks.append(
            self.model.register_forward_pre_hook(self._count_forward, with_kwargs=True)
        )

    @staticmethod
    def _check_device_placement(model):
        if getattr(model, "model_parallel", False):
            raise ValueError("SFT training_limits do not support model parallel placement")
        device_map = getattr(model, "hf_device_map", None)
        if device_map is None:
            return
        if not isinstance(device_map, Mapping):
            raise ValueError("SFT training_limits require a single-device placement map")
        devices = set()
        for placement in device_map.values():
            try:
                if type(placement) is int or (
                    isinstance(placement, str) and placement.isdecimal()
                ):
                    device = torch.device("cuda", int(placement))
                else:
                    device = torch.device(placement)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError("SFT training_limits do not support offload device maps") from exc
            if device.type not in ("cpu", "cuda"):
                raise ValueError("SFT training_limits require a single CPU or CUDA device")
            devices.add((device.type, (device.index or 0) if device.type == "cuda" else None))
        if len(devices) != 1:
            raise ValueError("SFT training_limits require a single device without offload")

    def set_initial_training_values(self, args, dataloader):
        values = list(super().set_initial_training_values(args, dataloader))
        # The pinned native loop flushes partial accumulation at every epoch end.
        # Cap its real epoch/update counts, rather than num_train_epochs, which
        # a positive max_steps otherwise overrides.
        values[0] = min(values[0], self.limits["max_data_passes"])
        values[6] = min(values[6], self.limits["max_data_passes"] * values[1])
        return tuple(values)

    def _count_forward(self, model, args, kwargs):
        if model.training and torch.is_grad_enabled():
            inputs = kwargs.get("input_ids", args[0] if args else None)
            count = int(inputs.shape[0])
            if self.data_examples_seen + count > self.example_budget:
                raise RuntimeError("SFT forward would exceed training_limits data budget")
            self.data_examples_seen += count

    def create_optimizer(self):
        optimizer = super().create_optimizer()

        def before_step(optimizer, args, kwargs):
            if self.optimizer_updates >= self.update_budget:
                raise RuntimeError("SFT optimizer would exceed training_limits update budget")

        def after_step(optimizer, args, kwargs):
            self.optimizer_updates += 1

        self.limit_hooks.extend((
            optimizer.register_step_pre_hook(before_step),
            optimizer.register_step_post_hook(after_step),
        ))
        return optimizer

    def limits_report(self):
        if self.data_examples_seen == self.example_budget:
            reason = "max_data_passes"
        elif self.limits["max_optimizer_updates"] <= self.requested_steps:
            reason = "max_optimizer_updates"
        else:
            reason = "max_steps"
        return {"training_limits": {
            **self.limits,
            "data_examples_seen": self.data_examples_seen,
            "optimizer_updates": self.optimizer_updates,
            "stop_reason": reason,
        }}

    def remove_limit_hooks(self):
        for hook in self.limit_hooks:
            hook.remove()


class _DPO(_ObservedLoss, DPOTrainer):
    pass


class _GRPO(_ObservedLoss, GRPOTrainer):
    pass


def _verify_checkpoint(model, tokenizer, prompt, output_dir):
    device = next(model.parameters()).device
    attention = model.config._attn_implementation
    try:
        # Use one CPU backend for both probes without allocating another actor on GPU.
        model.to("cpu")
        model.set_attn_implementation("eager")
        reloaded = AutoModelForCausalLM.from_pretrained(
            output_dir, local_files_only=True, dtype="auto", attn_implementation="eager"
        ).eval()
        expected_state, actual_state = model.state_dict(), reloaded.state_dict()
        if expected_state.keys() != actual_state.keys():
            raise RuntimeError("actor checkpoint state keys differ after reload")
        for name, expected in expected_state.items():
            actual = actual_state[name]
            if expected.dtype != actual.dtype or not torch.equal(expected, actual):
                raise RuntimeError(f"actor checkpoint state or dtype differs after reload: {name}")
        probe = tokenizer(prompt, return_tensors="pt")
        probe.pop("token_type_ids", None)
        with torch.inference_mode():
            expected = model(**probe).logits.float()
            actual = reloaded(**probe).logits.float()
        if not torch.allclose(actual, expected, atol=1e-5, rtol=1e-5):
            raise RuntimeError("actor checkpoint logits differ after reload")
        return {
            "reloaded": True,
            "reload_state_match": True,
            "reload_max_abs_difference": float((expected - actual).abs().max()),
            "reload_probe_device": "cpu",
            "reload_probe_attention": "eager",
            "reload_probe_dtype": str(next(reloaded.parameters()).dtype),
        }
    finally:
        model.set_attn_implementation(attention)
        model.to(device)


def _finish(trainer, tokenizer, records, config, output_dir, stage, observer, before, extra=None):
    trainer.train()
    model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
    after = _fingerprints(model)
    changed = any(before[name] != after.get(name) for name in before)
    losses = getattr(trainer, "observed_losses", [])
    if not losses or not observer.observations:
        raise RuntimeError("trainer did not perform an observed backward and optimizer step")
    if stage == "sft" and config.get("mode", "train") == "train":
        if not changed or not observer.finite or not observer.nonzero:
            raise RuntimeError(
                "SFT training requires changed parameters and observed finite nonzero gradients"
            )
    extra_report = extra() if extra is not None else {}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_saved = hasattr(model, "merge_and_unload")
    if adapter_saved:
        model.save_pretrained(output_dir / "adapter")
        model = model.merge_and_unload(safe_merge=True)
    origin = _model_origin(model, config)
    model.config.gadsby_model_origin = origin
    model.eval()
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    reload_report = _verify_checkpoint(model, tokenizer, records[0]["prompt"], output_dir)
    report = {
        "stage": stage,
        "steps": int(trainer.state.global_step),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_measurement": "first and last observed training forward passes before their optimizer steps",
        "finite_gradients": observer.finite and observer.observations > 0,
        "gradient_observations": observer.observations,
        "nonzero_gradients": observer.nonzero,
        "parameters_changed": changed,
        "checkpoint_dir": str(output_dir.resolve()),
        **reload_report,
        "seed": config["seed"],
        "data_ids": [row["id"] for row in records],
        "model_origin": origin,
        "mode": config.get("mode", "train"),
        "lane": config["lane"],
        "admission": [copy.deepcopy(dict(row)) for row in records],
        "config": dict(config),
        "adapter_saved": adapter_saved,
        "limitations": [
            "Engineering updates and checkpoint agreement do not establish rewrite quality."
        ],
    }
    report.update(extra_report)
    if stage == "grpo":
        report["policy_update_verified"] = changed and not report["all_groups_equal"]
    (output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def train_sft(
    model,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    output_dir: str | Path,
) -> dict:
    _admit(records, config, "sft")
    _validate_config(config, "sft")
    base_initialization = None
    if "initialization" in config:
        pin = config["initialization"]
        if type(pin) is not dict or set(pin) != {"path", "sha256"}:
            raise ValueError("initialization must contain exactly path and sha256")
        if type(pin["path"]) is not str or not pin["path"]:
            raise ValueError("initialization.path must be a nonempty string")
        base_context = authenticate_base_artifacts(pin["path"], expected_sha256=pin["sha256"])
        base_initialization = verify_fresh_base_model(
            model, tokenizer, base_context=base_context, config=config
        )
    elif config.get("editor_protocol") == "editor-v0.3":
        raise ValueError("editor-v0.3 requires initialization")
    _check_lengths(model, tokenizer, records, config, "sft")
    set_seed(config["seed"])
    observer = _GradientObserver()
    dataset = Dataset.from_list(
        [{"prompt": row["prompt"], "completion": row["target"]} for row in records]
    )
    trainer_class = _SFT
    trainer_options = {}
    args = _args(config, output_dir)
    if "training_limits" in config:
        trainer_class = _LimitedSFT
        limits = config["training_limits"]
        args["max_steps"] = min(config["max_steps"], limits["max_optimizer_updates"])
        trainer_options = {
            "limits": limits, "record_count": len(records), "requested_steps": config["max_steps"]
        }
    trainer = trainer_class(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(**args, max_length=None, completion_only_loss=True),
        callbacks=[observer],
        peft_config=_peft(config),
        **trainer_options,
    )

    def extra_report():
        report = trainer.limits_report() if "training_limits" in config else {}
        if base_initialization is not None:
            report["base_initialization"] = base_initialization
        return report

    try:
        return _finish(
            trainer,
            tokenizer,
            records,
            config,
            output_dir,
            "sft",
            observer,
            _fingerprints(trainer.model),
            extra_report,
        )
    finally:
        if "training_limits" in config:
            trainer.remove_limit_hooks()


def train_dpo(
    model,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    output_dir: str | Path,
    reference_model=None,
) -> dict:
    _admit(records, config, "dpo")
    _validate_config(config, "dpo")
    _check_lengths(model, tokenizer, records, config, "dpo")
    set_seed(config["seed"])
    if reference_model is model:
        raise ValueError("DPO reference must be separate from the actor")
    if reference_model is not None:
        actor_parameters = {id(parameter) for parameter in model.parameters()}
        if any(id(parameter) in actor_parameters for parameter in reference_model.parameters()):
            raise ValueError("DPO reference must not share actor parameters")
    if reference_model is None and not config.get("peft") and not hasattr(model, "peft_config"):
        reference_model = copy.deepcopy(model)
    if reference_model is not None:
        reference_model.requires_grad_(False).eval()
        reference_before = _fingerprints(reference_model)
    else:
        reference_before = None
    observer = _GradientObserver()
    dataset = Dataset.from_list(
        [{key: row[key] for key in ("prompt", "chosen", "rejected")} for row in records]
    )
    trainer = _DPO(
        model=model,
        ref_model=reference_model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=DPOConfig(**_args(config, output_dir), max_length=None, beta=config.get("beta", 0.1)),
        callbacks=[observer],
        peft_config=_peft(config),
    )
    frozen_names = {
        name for name, parameter in trainer.model.named_parameters() if not parameter.requires_grad
    }
    frozen_before = {
        name: digest
        for name, digest in _fingerprints(trainer.model).items()
        if name in frozen_names
    }

    def reference_report():
        if reference_model is None:
            current = _fingerprints(trainer.model)
            frozen = all(current.get(name) == digest for name, digest in frozen_before.items())
        else:
            frozen = _fingerprints(reference_model) == reference_before and all(
                p.grad is None or not torch.count_nonzero(p.grad)
                for p in reference_model.parameters()
            )
        if not frozen:
            raise RuntimeError("DPO reference parameters or gradients changed")
        return {
            "reference_frozen": True,
            "reference_mode": "disabled_adapter" if reference_model is None else "separate_model",
        }

    return _finish(
        trainer,
        tokenizer,
        records,
        config,
        output_dir,
        "dpo",
        observer,
        _fingerprints(trainer.model),
        reference_report,
    )


def train_grpo(
    model,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    reward: RewriteReward,
    config: Mapping[str, Any],
    output_dir: str | Path,
) -> dict:
    _admit(records, config, "grpo")
    _validate_config(config, "grpo")
    _check_lengths(model, tokenizer, records, config, "grpo")
    if not isinstance(reward, RewriteReward):
        raise TypeError("reward must be a RewriteReward")
    set_seed(config["seed"])
    observer = _GradientObserver()
    reward_logs, group_stds = [], []
    reward_before = [_fingerprints(reward_model) for reward_model in reward.models]
    actor_parameters = {id(parameter) for parameter in model.parameters()}
    if any(
        id(parameter) in actor_parameters
        for reward_model in reward.models
        for parameter in reward_model.parameters()
    ):
        raise ValueError("reward models must not share actor parameters")

    def composite_reward(prompts, completions, source, required_facts, id, **kwargs):
        if not len(prompts) == len(completions) == len(source) == len(required_facts) == len(id):
            raise ValueError("GRPO source and required facts do not align with completions")
        if len(completions) % 6:
            raise ValueError("GRPO reward batch must contain complete groups of six")
        results = reward.score(source, completions, required_facts)
        for start in range(0, len(results), 6):
            if len(set(id[start : start + 6])) != 1:
                raise ValueError("GRPO generation group mixed source records")
            values = torch.tensor(
                [row["reward"] for row in results[start : start + 6]], dtype=torch.float64
            )
            group_stds.append(float(values.std(unbiased=False)))
        for record_id, src, output, facts, result in zip(
            id, source, completions, required_facts, results, strict=True
        ):
            reward_logs.append(
                {
                    "id": record_id,
                    "source": src,
                    "completion": output,
                    "required_facts": list(facts),
                    **result,
                }
            )
        return [row["reward"] for row in results]

    dataset = Dataset.from_list(
        [
            {key: copy.deepcopy(row[key]) for key in ("id", "prompt", "source", "required_facts")}
            for row in records
        ]
    )
    trainer = _GRPO(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        reward_funcs=composite_reward,
        args=GRPOConfig(
            **_args(config, output_dir),
            num_generations=6,
            max_completion_length=config["max_new_tokens"],
            use_vllm=False,
            beta=config.get("beta", 0.0),
            temperature=config.get("temperature", 1.0),
            generation_kwargs=dict(config.get("generation_kwargs", {})),
        ),
        callbacks=[observer],
        peft_config=_peft(config),
    )

    def reward_report():
        if not group_stds:
            raise RuntimeError("GRPO did not produce an observed reward group")
        frozen = all(
            _fingerprints(reward_model) == before
            and all(
                not p.requires_grad and (p.grad is None or not torch.count_nonzero(p.grad))
                for p in reward_model.parameters()
            )
            for reward_model, before in zip(reward.models, reward_before, strict=True)
        )
        if not frozen:
            raise RuntimeError("reward model parameters or gradients changed")
        return {
            "group_size": 6,
            "completion_count": len(reward_logs),
            "group_reward_std": sum(group_stds) / len(group_stds),
            "group_reward_stds": group_stds,
            "all_groups_equal": all(value == 0 for value in group_stds),
            "reward_components": reward_logs,
            "reward_config": asdict(reward.config),
            "reward_callback_origin": config.get(
                "reward_callback_origin",
                "synthetic smoke callbacks" if config.get("mode") == "smoke" else "unspecified",
            ),
            "reward_model_count": len(reward.models),
            "reward_models_frozen": frozen,
        }

    return _finish(
        trainer,
        tokenizer,
        records,
        config,
        output_dir,
        "grpo",
        observer,
        _fingerprints(trainer.model),
        reward_report,
    )
