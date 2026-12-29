"""Finite local saved-generation command. Outputs are unscored evidence only."""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from actor.evaluation import validate_editor_benchmark

_MIB = 1024 ** 2
_BINDINGS = ("benchmark", "protocol", "policy", "base_initialization", "candidate_inventory", "training_report")
_METHODS = ("authenticate_base", "load_tokenizer", "load_model", "verify_base", "verify_candidate",
            "clock", "measure_start", "measure_end", "release")


def _require(value):
    if not value:
        raise ValueError("Invalid saved generation input")


def _schema(value, fields):
    _require(type(value) is dict and set(value) == set(fields))


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hash(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result)
            result[key] = value
        return result

    def constant(value):
        raise ValueError("Invalid JSON number")

    def finite_float(value):
        number = float(value)
        _require(math.isfinite(number))
        return number

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant, parse_float=finite_float)


def _relative(value):
    _require(type(value) is str and bool(value) and not any(item in value for item in ("\\", ":")))
    _require(not value.startswith("/") and all(part not in ("", ".", "..") for part in value.split("/")))
    return Path(*value.split("/"))


def _chain(path):
    for member in (*reversed(path.parents), path):
        _require(not stat.S_ISLNK(member.lstat().st_mode))


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_nlink,
            info.st_mtime_ns, info.st_ctime_ns)


class _Inputs:
    def __init__(self):
        self.files = {}
        self.trees = []
        self.check = lambda: None

    def read(self, path, limit, *, pin=None, size=None, collect=True):
        self.check()
        path = Path(os.path.abspath(path))
        _chain(path)
        before = path.lstat()
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size <= limit)
        if size is not None:
            _require(before.st_size == size)
        digest, blocks, length = hashlib.sha256(), [], 0
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as stream:
            _require(_identity(os.fstat(stream.fileno())) == _identity(before))
            while block := stream.read(_MIB):
                self.check()
                length += len(block)
                _require(length <= limit)
                digest.update(block)
                if collect:
                    blocks.append(block)
            _require(_identity(os.fstat(stream.fileno())) == _identity(before))
        _require(_identity(path.lstat()) == _identity(before) and length == before.st_size)
        _chain(path)
        self.check()
        actual = digest.hexdigest()
        _require(pin is None or (_hash(pin) and actual == pin))
        record = (actual, length, _identity(before))
        _require(path not in self.files or self.files[path] == record)
        self.files[path] = record
        return b"".join(blocks) if collect else actual

    def tree(self, root):
        self.check()
        _chain(root)
        _require(root.is_dir())
        result = []

        def walk(directory, depth):
            self.check()
            _require(depth <= 4)
            for path in sorted(directory.iterdir()):
                info = path.lstat()
                _require(not stat.S_ISLNK(info.st_mode))
                if stat.S_ISDIR(info.st_mode):
                    walk(path, depth + 1)
                else:
                    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
                    _require(len(path.relative_to(root).parts) <= 4)
                    result.append(path.relative_to(root).as_posix())
                    _require(len(result) <= 128)
        walk(root, 0)
        self.check()
        return sorted(result)

    def recheck(self):
        for root, names in self.trees:
            _require(self.tree(root) == names)
        for path, (pin, size, identity) in list(self.files.items()):
            self.read(path, size, pin=pin, size=size, collect=False)


def _candidate(inputs, path, raw):
    value = _json(raw)
    _schema(value, ("schema_version", "root", "files"))
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1)
    root = path.parent / _relative(value["root"])
    _require(type(value["files"]) is list and 1 <= len(value["files"]) <= 128)
    entries, total = {}, 0
    for entry in value["files"]:
        _schema(entry, ("path", "bytes", "sha256"))
        relative = _relative(entry["path"])
        _require(len(relative.parts) <= 4 and entry["path"] not in entries)
        _require(type(entry["bytes"]) is int and entry["bytes"] >= 1 and _hash(entry["sha256"]))
        _require(relative.suffix in (".json", ".safetensors", ".txt", ".model")
                 or relative.name in ("chat_template.jinja", "README.md"))
        entries[entry["path"]] = entry
        total += entry["bytes"]
    _require(list(entries) == sorted(entries) and total <= 16 * 1024 ** 3)
    _require(inputs.tree(root) == list(entries))
    inputs.trees.append((root, list(entries)))
    _require({"config.json", "tokenizer.json", "tokenizer_config.json"} <= set(entries))
    weights = sorted(name for name in entries if "/" not in name and name.endswith(".safetensors"))
    if "model.safetensors" in weights:
        _require(weights == ["model.safetensors"] and "model.safetensors.index.json" not in entries)
    else:
        _require(1 <= len(weights) <= 16 and weights == [
            f"model-{i:05d}-of-{len(weights):05d}.safetensors" for i in range(1, len(weights) + 1)])
        _require("model.safetensors.index.json" in entries)
    for name, entry in entries.items():
        inputs.read(root / name, entry["bytes"], pin=entry["sha256"], size=entry["bytes"], collect=False)
    if "model.safetensors.index.json" in entries:
        entry = entries["model.safetensors.index.json"]
        index = _json(inputs.read(root / entry["path"], min(entry["bytes"], 8 * _MIB), pin=entry["sha256"]))
        _schema(index, ("metadata", "weight_map"))
        _require(type(index["weight_map"]) is dict and bool(index["weight_map"])
                 and set(index["weight_map"].values()) == set(weights))
    return root, entries


def _load_inputs(config_path, *, dependencies, started):
    inputs = _Inputs()
    config_path = Path(os.path.abspath(config_path))
    raw = inputs.read(config_path, _MIB)
    config = _json(raw)
    _schema(config, ("schema_version", "limits", *_BINDINGS))
    _require(type(config["schema_version"]) is int and config["schema_version"] == 1)
    limits = config["limits"]
    _schema(limits, ("wall_seconds", "case_seconds"))
    _require(type(limits["wall_seconds"]) is int and 1 <= limits["wall_seconds"] <= 14400
             and type(limits["case_seconds"]) is int and 1 <= limits["case_seconds"] <= 120
             and limits["case_seconds"] <= limits["wall_seconds"])
    end = started + limits["wall_seconds"]
    inputs.check = lambda: _deadline(dependencies, end)
    inputs.check()
    paths, blobs = {}, {}
    for name in _BINDINGS:
        binding = config[name]
        _schema(binding, ("path", "sha256"))
        _require(_hash(binding["sha256"]))
        paths[name] = config_path.parent / _relative(binding["path"])
        limit = _MIB if name in ("base_initialization", "candidate_inventory") else 8 * _MIB
        blobs[name] = inputs.read(paths[name], limit, pin=binding["sha256"])
    benchmark = [_json(line) for line in blobs["benchmark"].splitlines()]
    protocol, base, training = (_json(blobs[name]) for name in ("protocol", "base_initialization", "training_report"))
    _json(blobs["policy"])
    validate_editor_benchmark(benchmark, manifest=protocol)
    _require(protocol["artifacts"]["benchmark_raw_sha256"] == config["benchmark"]["sha256"]
             and protocol["fidelity_policy_sha256"] == config["policy"]["sha256"]
             and protocol["artifacts"]["outputs_raw_sha256"] is None
             and protocol["artifacts"]["fidelity_raw_sha256"] is None
             and protocol["candidate_checkpoint_sha256"] is None)
    _require(type(base) is dict and base.get("purpose") == "externally_reviewed_base"
             and base.get("kind") == "sft_base_initialization_manifest_v1"
             and base["base"]["model_id"] == protocol["model"]["id"]
             and base["base"]["revision"] == protocol["model"]["revision"]
             and base["tokenizer"]["revision"] == protocol["model"]["tokenizer_revision"]
             and base["load_policy"]["attention"] == "sdpa")
    base_root = paths["base_initialization"].parent / "base"
    _require(type(base["files"]) is list and 1 <= len(base["files"]) <= 64)
    base_names, total = [], 0
    for entry in base["files"]:
        _schema(entry, ("path", "role", "bytes", "sha256"))
        relative = _relative(entry["path"])
        _require(len(relative.parts) == 1 and type(entry["bytes"]) is int and entry["bytes"] >= 1)
        total += entry["bytes"]
        _require(total <= 16 * 1024 ** 3 and _hash(entry["sha256"]))
        inputs.read(base_root / relative, entry["bytes"], pin=entry["sha256"], size=entry["bytes"], collect=False)
        base_names.append(entry["path"])
    _require(base_names == sorted(set(base_names)) and inputs.tree(base_root) == base_names)
    inputs.trees.append((base_root, base_names))
    candidate_root, entries = _candidate(inputs, paths["candidate_inventory"], blobs["candidate_inventory"])
    report_name = paths["training_report"].relative_to(candidate_root).as_posix()
    _require(report_name in entries and entries[report_name]["sha256"] == config["training_report"]["sha256"])
    _require(type(training) is dict and training.get("stage") == "sft" and training.get("mode") == "train"
             and training.get("lane") == "research" and type(training.get("seed")) is int
             and training["seed"] == 17 and type(training.get("steps")) is int and 1 <= training["steps"] <= 500)
    _require(all(training.get(flag) is True for flag in ("reloaded", "reload_state_match", "parameters_changed",
        "finite_gradients", "nonzero_gradients", "adapter_saved")))
    _require(training["base_initialization"]["manifest_sha256"] == config["base_initialization"]["sha256"]
             and training["model_origin"] == protocol["model"]["id"] + "@" + protocol["model"]["revision"])
    return inputs, config, paths, benchmark, protocol, base, base_root, candidate_root, training, _sha(raw)


def _sync_dir(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _exclusive(path, raw, limit):
    _require(len(raw) <= limit)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_dir(path.parent)


class _GlobalDeadline(TimeoutError):
    pass


class _CaseDeadline(TimeoutError):
    pass


def _now(deps):
    value = deps.clock()
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
    return value


def _deadline(deps, end, case_end=None):
    now = _now(deps)
    if now >= end:
        raise _GlobalDeadline("Global generation deadline")
    if case_end is not None and now >= case_end:
        raise _CaseDeadline("Case generation deadline")


def _status(runtime_kind):
    return {"status": "GENERATION_FAILED", "exit_code": 1, "runtime_kind": runtime_kind,
            "native_verification": False, "scoring_status": "not_run", "human_review_status": "pending",
            "writing_improvement_supported": False, "rows": 0, "generation_failures": 0}


def _raw_row(row, arm, ids, output, decoded, prompt_count, finish, elapsed=None, peak=None, error=None):
    return {"id": row["id"], "arm": arm, "source": row["source"],
        "source_sha256": _sha(row["source"].encode("utf-8")), "output": output,
        "output_sha256": _sha(output.encode("utf-8")), "decoded_raw": decoded,
        "prompt_tokens": prompt_count, "completion_token_ids": ids, "finish_reason": finish,
        "empty_output": not output.strip(), "token_budget_exhausted": finish == "length",
        "generation_failed": finish == "error", "unfinished_output": finish in ("length", "error"),
        "latency_seconds": elapsed, "peak_memory_bytes": peak,
        "measurement_reason": "no generation" if finish == "identity" else
            "measurement unavailable" if elapsed is None or peak is None else None, "error_class": error}


def _generate_case(model, tokenizer, row, prompt, deps, end, case_seconds, generation_config):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    case_end = min(end, _now(deps) + case_seconds)

    class Deadline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            _deadline(deps, end, case_end)
            return False

    ids, output, decoded, elapsed, peak, error, finish = [], "", "", None, None, None, "error"
    handle, started = None, False
    try:
        _deadline(deps, end, case_end)
        input_ids = torch.tensor([prompt], dtype=torch.long, device=model.device)
        attention_mask = torch.ones_like(input_ids)
        handle = deps.measure_start()
        started = True
        with torch.inference_mode():
            generated = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                generation_config=generation_config, stopping_criteria=StoppingCriteriaList([Deadline()]))
        _require(isinstance(generated, torch.Tensor) and generated.ndim == 2 and generated.shape[0] == 1
                 and generated.dtype in (torch.int32, torch.int64))
        complete = generated[0].tolist()
        ids = complete[len(prompt):]
        _deadline(deps, end, case_end)
        _require(complete[:len(prompt)] == prompt and len(ids) <= 384
                 and all(type(token) is int and token >= 0 for token in ids))
        eos = tokenizer.eos_token_id
        _require(bool(ids) and (eos not in ids[:-1]))
        finish = "eos" if ids[-1] == eos else "length"
        _require(finish == "eos" or len(ids) == 384)
        decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        output = tokenizer.decode(ids[:-1] if finish == "eos" else ids,
                                  skip_special_tokens=False, clean_up_tokenization_spaces=False)
        _require(type(decoded) is str and type(output) is str)
        _deadline(deps, end, case_end)
    except _GlobalDeadline:
        raise
    except Exception as exc:
        error, finish = type(exc).__name__, "error"
        if type(output) is not str:
            output = ""
        if type(decoded) is not str:
            decoded = ""
    finally:
        if started:
            try:
                elapsed, peak = deps.measure_end(handle)
                _require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0
                         and type(peak) is int and peak >= 0)
            except Exception as exc:
                elapsed, peak = None, None
                error, finish = type(exc).__name__, "error"
    _deadline(deps, end)
    return _raw_row(row, "", ids, output, decoded, len(prompt), finish, elapsed, peak, error)


def generate_saved(config_path, output_dir, *, dependencies=None):
    """Run finite authenticated local generation; supplied dependencies are test-only."""
    native = dependencies is None
    result = _status("native" if native else "injected_test")
    created, stage, raw_stream, model = False, "inputs", None, None
    try:
        output_dir = None if output_dir is None else Path(os.path.abspath(output_dir))
        if native:
            from actor.generation import NativeDependencies
            dependencies = NativeDependencies()
        deps = dependencies
        _require(all(callable(getattr(deps, name, None)) for name in _METHODS))
        started = _now(deps)
        inputs, config, paths, benchmark, protocol, base, base_root, candidate_root, training, config_sha = _load_inputs(
            config_path, dependencies=deps, started=started)
        end = started + config["limits"]["wall_seconds"]
        _require(output_dir is not None and not os.path.lexists(output_dir))
        _chain(output_dir.parent)
        _require(not output_dir.is_relative_to(base_root) and not output_dir.is_relative_to(candidate_root))
        _deadline(deps, end)
        context = deps.authenticate_base(paths["base_initialization"], expected_sha256=config["base_initialization"]["sha256"])
        _require(type(context) is dict and context.get("manifest") == base
                 and context.get("manifest_sha256") == config["base_initialization"]["sha256"]
                 and Path(context["artifact_root"]) == base_root)
        _deadline(deps, end)
        inputs.recheck()
        output_dir.mkdir(mode=0o700)
        created = True
        attempt = {"schema_version": 1, "config_sha256": config_sha, "runtime_kind": result["runtime_kind"],
                   "native_verification": False, "status": "STARTED_UNSCORED", "limits": config["limits"]}
        attempt_bytes = _canonical(attempt)
        _exclusive(output_dir / "attempt.json", attempt_bytes, _MIB)
        stage = "tokenizer"
        _deadline(deps, end)
        tokenizer = deps.load_tokenizer(base_root)
        _deadline(deps, end)
        for token in (tokenizer.eos_token_id, tokenizer.pad_token_id):
            _require(type(token) is int and token >= 0)
        prompts = []
        for row in benchmark:
            _deadline(deps, end)
            prompt = tokenizer.encode(protocol["generation"]["prompt"].format(source=row["source"]),
                                      add_special_tokens=True, truncation=False)
            _require(type(prompt) is list and 1 <= len(prompt) <= 640
                     and all(type(token) is int and token >= 0 for token in prompt))
            prompts.append(prompt)
        import torch
        from transformers import GenerationConfig
        generation_config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=384, use_cache=True,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        torch.manual_seed(17)
        if native:
            torch.cuda.manual_seed_all(17)
        verify_config = {"mode": "train", "lane": "research", "device": "cuda", "seed": 17,
            "bf16": True, "model": {"id": protocol["model"]["id"], "revision": protocol["model"]["revision"]},
            "initialization": {"path": str(paths["base_initialization"]), "sha256": config["base_initialization"]["sha256"]},
            "attn_implementation": "sdpa", "peft": {"r": 32, "lora_alpha": 64,
                                                    "lora_dropout": 0, "target_modules": "all-linear"}}
        raw_digest, raw_size = hashlib.sha256(), 0
        bindings_bytes = None

        def append(row):
            nonlocal raw_size
            _deadline(deps, end)
            raw = _canonical(row) + b"\n"
            _require(raw_size + len(raw) <= 32 * _MIB)
            raw_stream.write(raw)
            raw_stream.flush()
            os.fsync(raw_stream.fileno())
            raw_digest.update(raw)
            raw_size += len(raw)
            result["rows"] += 1
            result["generation_failures"] += row["generation_failed"]
            _deadline(deps, end)

        for arm, root in (("base", base_root), ("candidate", candidate_root)):
            stage = arm + "_integrity"
            _deadline(deps, end)
            inputs.recheck()
            _deadline(deps, end)
            try:
                stage = arm + "_load"
                model = deps.load_model(root)
                _deadline(deps, end)
                stage = arm + "_verification"
                if arm == "base":
                    receipt = deps.verify_base(model, tokenizer, base_context=context, config=verify_config)
                    _deadline(deps, end)
                    bindings = {"schema_version": 1, "runtime_kind": result["runtime_kind"],
                        "native_verification": native, "config_sha256": config_sha,
                        "inputs": {name: config[name] for name in _BINDINGS}, "protocol": protocol,
                        "base_receipt": receipt, "generation": protocol["generation"],
                        "native_load": {"local_files_only": True, "trust_remote_code": False,
                            "use_safetensors": True, "dtype": "bfloat16", "attn_implementation": "sdpa",
                            "device": "cuda", "sequential_arms": True},
                        "decode": {"eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
                            "skip_special_tokens": False, "clean_up_tokenization_spaces": False,
                            "remove_exactly_one_final_eos": True},
                        "deadlines": "cooperative; terminal status publication commits the run; stalled calls cannot be preempted"}
                    bindings_bytes = _canonical(bindings)
                    _exclusive(output_dir / "bindings.json", bindings_bytes, 8 * _MIB)
                    fd = os.open(output_dir / "raw-generations.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    raw_stream = os.fdopen(fd, "wb")
                    _sync_dir(output_dir)
                else:
                    deps.verify_candidate(model, base_context=context, training_report=training)
                    _deadline(deps, end)
                stage = arm + "_generation"
                for row, prompt in zip(benchmark, prompts):
                    generated = _generate_case(model, tokenizer, row, prompt, deps, end,
                                              config["limits"]["case_seconds"], generation_config)
                    generated["arm"] = arm
                    append(generated)
            finally:
                if model is not None:
                    try:
                        deps.release(model)
                    finally:
                        model = None
                        gc.collect()
            _deadline(deps, end)
            inputs.recheck()
            _deadline(deps, end)
        stage = "identity"
        for row in benchmark:
            append(_raw_row(row, "unchanged_input", [], row["source"], row["source"], None, "identity"))
        raw_stream.close()
        raw_stream = None
        stage = "commitment"
        _deadline(deps, end)
        inputs.recheck()
        verifier = _Inputs()
        verifier.read(output_dir / "attempt.json", _MIB, pin=_sha(attempt_bytes))
        verifier.read(output_dir / "bindings.json", 8 * _MIB, pin=_sha(bindings_bytes))
        verifier.read(output_dir / "raw-generations.jsonl", 32 * _MIB, pin=raw_digest.hexdigest(), size=raw_size, collect=False)
        _deadline(deps, end)
        _require(result["rows"] == 360)
        result.update(status="GENERATED_UNSCORED", exit_code=0, native_verification=native,
                      raw_generations_sha256=raw_digest.hexdigest(), bindings_sha256=_sha(bindings_bytes),
                      attempt_sha256=_sha(attempt_bytes))
        # Durable terminal publication is the commit point. A later clock sample
        # cannot replace an immutable committed status with a competing result.
        _deadline(deps, end)
        _exclusive(output_dir / "status.json", _canonical(result), _MIB)
    except Exception as exc:
        result.update(status="GENERATION_FAILED", exit_code=1, native_verification=False,
                      failure_stage=stage, error_class=type(exc).__name__)
        if raw_stream is not None:
            try:
                raw_stream.close()
            except Exception:
                pass
        if created:
            try:
                _exclusive(output_dir / "status.json", _canonical(result), _MIB)
            except Exception:
                pass
    return result


def main():
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError("Invalid command")
    try:
        parser = Parser(description=__doc__)
        commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
        generate = commands.add_parser("generate")
        generate.add_argument("--config", required=True)
        generate.add_argument("--output", required=True)
        args = parser.parse_args()
        result = generate_saved(args.config, args.output)
    except Exception as exc:
        result = _status("native")
        result.update(failure_stage="command", error_class=type(exc).__name__)
    print(_canonical(result).decode("utf-8"))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
