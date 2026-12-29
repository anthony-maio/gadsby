"""Profile bounded G=6 generation and a resident, frozen reward stack offline.

This is a noncommercial internal research measurement, not policy training or
validation of rewrite quality. Text artifacts must remain in ignored runs/.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ACTOR_ID = "Qwen/Qwen3-0.6B"
ACTOR_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FIDELITY_ID = "BAAI/bge-large-en-v1.5"
FIDELITY_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
GROUP_SIZE = 6


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def progress(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def finite_tree(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("A reward component contains a nonfinite value")
    if isinstance(value, dict):
        for child in value.values():
            finite_tree(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            finite_tree(child)


def gpu_guard(torch, device, minimum_gib):
    if device.type != "cuda":
        return {"passed": True, "device": str(device), "minimum_free_gib": 0}
    index = device.index if device.index is not None else torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    result = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-gpu=memory.free",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10)
    smi_free = int(result.stdout.strip()) * 2**20
    planning_free = min(free, smi_free)
    return {"passed": planning_free >= minimum_gib * 2**30,
            "cuda_free_bytes": free, "nvidia_smi_free_bytes": smi_free,
            "planning_free_bytes": planning_free, "total_bytes": total,
            "minimum_free_gib": minimum_gib}


def memory(torch, device):
    if device.type != "cuda":
        return None
    return {"allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def synchronize(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def select_passages(path, metadata, count):
    from data_pipeline.schema import read_jsonl

    rows = read_jsonl(path)
    admitted = metadata.get("admission")
    if not admitted or any(row["split"] != "train" for row in admitted):
        raise ValueError("Critic must identify its training-only admission records")
    trained_sources = {row["source_id"] for row in admitted}
    trained_groups = {row["group_id"] for row in admitted}
    candidates = [row for row in rows if row["split"] == "validation"
                  and row.get("editlens", {}).get("text_type") == "human_written"
                  and not row["provenance"]["synthetic"]
                  and not row["provenance"]["fixture"] and len(row["text"].split()) >= 50]
    # Prefer complete 50-150 word passages, then stable record IDs. No reward selection.
    candidates.sort(key=lambda row: (len(row["text"].split()) > 150, row["id"]))
    selected, seen_sources, seen_groups = [], set(), set()
    for row in candidates:
        if row["source_id"] in trained_sources or row["group_id"] in trained_groups:
            raise ValueError("Validation passage overlaps checkpoint training admission")
        if row["source_id"] in seen_sources or row["group_id"] in seen_groups:
            continue
        matches = list(re.finditer(r"\S+", row["text"]))
        source = row["text"][:matches[149].end()] if len(matches) > 150 else row["text"]
        selected.append({"id": row["id"], "source_id": row["source_id"],
                         "group_id": row["group_id"], "split": row["split"],
                         "original_word_count": len(matches), "selected_word_count": len(source.split()),
                         "truncated_at_complete_word": len(matches) > 150,
                         "selected_sha256": digest(source), "source": source,
                         "required_facts": [fact for fact in row["required_facts"] if fact in source],
                         "original_required_fact_count": len(row["required_facts"]),
                         "selected_required_fact_count": sum(fact in source
                                                             for fact in row["required_facts"]),
                         "provenance": row["provenance"], "editlens": row["editlens"]})
        seen_sources.add(row["source_id"])
        seen_groups.add(row["group_id"])
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError("Not enough source-disjoint validation human passages")
    return selected


def cached_license(model_id, revision):
    from huggingface_hub import hf_hub_download

    try:
        card = Path(hf_hub_download(model_id, "README.md", revision=revision,
                                   local_files_only=True, token=False))
    except OSError:
        return {"declared_license": None, "evidence": "README.md absent from local cache"}
    match = re.search(r"(?m)^license:\s*([^\n]+)", card.read_text(encoding="utf-8"))
    return {"declared_license": match.group(1).strip() if match else None,
            "card_sha256": file_digest(card), "evidence": "pinned locally cached model card"}


class TimedCallback:
    def __init__(self, callback, name, torch, device):
        self.callback, self.name = callback, name
        self.model = callback.model
        self.torch, self.device = torch, device
        self.calls, self.last_values = [], None

    def __call__(self, *args):
        synchronize(self.torch, self.device)
        started = time.perf_counter()
        values = self.callback(*args)
        synchronize(self.torch, self.device)
        self.calls.append({"seconds": time.perf_counter() - started, "count": len(values)})
        finite_tree(values)
        self.last_values = values
        return values


def assert_scores(rows):
    for row in rows:
        for key in ("reward", "style", "humanizer_probability", "fidelity", "mean_nll",
                    "length_ratio", "repetition"):
            if not isinstance(row[key], (int, float)) or not math.isfinite(row[key]):
                raise ValueError(f"Missing or nonfinite reward component: {key}")
        if row["hard_fail"] != bool(row["reasons"]):
            raise ValueError("Reward hard-fail status disagrees with guard reasons")


def controlled_pairs():
    source = (
        "The town library received 17 new history books on Monday. The librarian did not "
        "place them on the public shelves because the catalog records were incomplete. "
        "Staff kept the books in the storage room near the front desk while they checked "
        "each title. The library remained open during its regular afternoon hours, and "
        "visitors could continue borrowing the older books."
    )
    return [("same_number", source, source, False),
            ("changed_number", source, source.replace("17", "71"), True),
            ("same_negation", source, source, False),
            ("changed_negation", source, source.replace("did not place", "did place"), True)]


def run(args, report):
    # A cache miss must fail locally, never trigger a download or API request.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from actor.rewards import RewardConfig, RewriteReward
    from cli.modeling import ChunkedFidelity, CriticCallback, ReferenceNLL
    from critic.train import load_critic

    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only cpu and cuda devices are supported")
    if device.type == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 support is required")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    report["resolved_device"] = str(device)
    report["versions"] = {name: importlib.metadata.version(name) for name in
                          ("torch", "transformers", "tokenizers", "safetensors")}
    report["gpu_name"] = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    report["guards"] = {"before_loading": gpu_guard(torch, device, 8)}
    if not report["guards"]["before_loading"]["passed"]:
        raise RuntimeError("Less than 8 GiB free before loading; close other GPU work and retry")
    metadata_path = args.critic / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("objective_stage") != "stage2" or metadata.get("lane") != "research":
        raise ValueError("Expected the trained stage2 research checkpoint")
    if any(row["provenance"]["humanizer_applied"] for row in metadata.get("admission", [])):
        raise ValueError("This profile assumes no humanizer-positive training records")
    selected = select_passages(args.data, metadata, args.groups)
    report["selection"] = [{key: value for key, value in row.items()
                            if key not in {"source", "required_facts"}} for row in selected]
    report["data_sha256"] = file_digest(args.data)
    report["critic"] = {"metadata": metadata, "metadata_sha256": file_digest(metadata_path),
                        "checkpoint_file_sha256": {str(path.relative_to(args.critic)): file_digest(path)
                                                   for path in sorted(args.critic.rglob("*"))
                                                   if path.is_file()}}
    report["model_licenses"] = {
        "actor_and_reference": cached_license(ACTOR_ID, ACTOR_REVISION),
        "fidelity": cached_license(FIDELITY_ID, FIDELITY_REVISION),
        "critic_backbone": cached_license(metadata["model_reference"], metadata["model_revision"]),
        "critic_training_data": sorted({row["provenance"]["source_license"]
                                        for row in metadata["admission"]}),
        "source_rights_note": "Original source rights remain applicable. Research use only.",
    }
    write_json(args.output / "report.json", report)
    progress("loading_full_frozen_stack")
    started = time.perf_counter()
    critic, critic_tokenizer, _ = load_critic(args.critic, device="cpu")
    critic.float().to(device).requires_grad_(False).eval()
    fidelity = ChunkedFidelity(FIDELITY_ID, FIDELITY_REVISION, device=str(device),
                              local_files_only=True, max_length=256, pooling="cls")
    fidelity.model.float()
    tokenizer = AutoTokenizer.from_pretrained(ACTOR_ID, revision=ACTOR_REVISION,
                                              local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model_options = {"revision": ACTOR_REVISION, "local_files_only": True,
                     "trust_remote_code": False, "dtype": torch.bfloat16,
                     "attn_implementation": "sdpa"}
    actor = AutoModelForCausalLM.from_pretrained(ACTOR_ID, **model_options)
    reference = AutoModelForCausalLM.from_pretrained(ACTOR_ID, **model_options)
    models = {"critic": critic, "fidelity": fidelity.model, "actor": actor, "reference": reference}
    for name, model in models.items():
        if sum(parameter.numel() for parameter in model.parameters()) > 2_000_000_000:
            raise ValueError(f"{name} exceeds the two-billion-parameter local limit")
        model.to(device).requires_grad_(False).eval()
    if next(actor.parameters()).data_ptr() == next(reference.parameters()).data_ptr():
        raise ValueError("Actor and reference must have separate parameter storage")
    for name, model in models.items():
        dtype = torch.float32 if name in {"critic", "fidelity"} else torch.bfloat16
        if any(parameter.dtype != dtype or parameter.requires_grad for parameter in model.parameters()):
            raise ValueError(f"Unexpected dtype or unfrozen parameter in {name}")
    synchronize(torch, device)
    report["load_seconds"] = time.perf_counter() - started
    report["resident_models"] = {name: {"parameters": sum(p.numel() for p in model.parameters()),
                                      "parameter_bytes": sum(p.numel() * p.element_size()
                                                             for p in model.parameters()),
                                      "dtype": str(next(model.parameters()).dtype), "frozen": True}
                                 for name, model in models.items()}
    report["resident_memory"] = memory(torch, device)
    report["guards"]["after_loading"] = gpu_guard(torch, device, 2)
    if not report["guards"]["after_loading"]["passed"]:
        raise RuntimeError("Less than 2 GiB free with the full stack resident")
    config = RewardConfig(humanizer_weight=0)
    callbacks = [TimedCallback(callback, name, torch, device) for name, callback in (
        ("critic", CriticCallback(critic, critic_tokenizer, device=str(device),
                                  window_size=metadata["window_size"], stride=metadata["stride"],
                                  repeat2=metadata["repeat2"])),
        ("fidelity", fidelity), ("reference_nll", ReferenceNLL(reference, tokenizer,
                                                             device=str(device))))]
    reward = RewriteReward(*callbacks, config=config)
    report["reward_config"] = asdict(config)
    report["generation"] = []
    artifacts, sources, completions, required_facts = [], [], [], []
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    for group_index, passage in enumerate(selected):
        report["guards"][f"before_generation_{group_index}"] = gpu_guard(torch, device, 2)
        if not report["guards"][f"before_generation_{group_index}"]["passed"]:
            raise RuntimeError("GPU headroom fell below 2 GiB before generation")
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Rewrite the passage clearly and naturally while "
              "preserving every fact, number, and negation. Return only the rewritten passage.\n\n"
              + passage["source"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        synchronize(torch, device)
        started = time.perf_counter()
        with torch.inference_mode():
            sequences = actor.generate(**inputs, max_new_tokens=256, do_sample=True,
                                       temperature=0.8, top_p=1.0, top_k=0,
                                       num_return_sequences=GROUP_SIZE,
                                       pad_token_id=tokenizer.pad_token_id,
                                       eos_token_id=tokenizer.eos_token_id, use_cache=True)
        synchronize(torch, device)
        seconds = time.perf_counter() - started
        new_ids = sequences[:, inputs["input_ids"].shape[1]:].cpu().tolist()
        outputs = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        token_counts = [next((i + 1 for i, token in enumerate(ids)
                             if token == tokenizer.eos_token_id), len(ids)) for ids in new_ids]
        generation = {"group_index": group_index, "id": passage["id"], "seconds": seconds,
                      "prompt_tokens": inputs["input_ids"].shape[1], "generated_token_counts": token_counts,
                      "hit_token_limit": [count == 256 and ids[count - 1] != tokenizer.eos_token_id
                                          for count, ids in zip(token_counts, new_ids, strict=True)],
                      "tokens_per_second": sum(token_counts) / seconds,
                      "memory": memory(torch, device)}
        report["generation"].append(generation)
        artifacts.append({"passage": passage, "prompt": prompt, "completions": outputs,
                          "generated_token_ids": new_ids, "generation": generation})
        write_json(args.output / "texts.json", artifacts)
        if len(outputs) != GROUP_SIZE or any(not output.strip() for output in outputs):
            raise ValueError("Generation did not produce six nonempty completions")
        sources.extend([passage["source"]] * GROUP_SIZE)
        completions.extend(outputs)
        required_facts.extend([passage["required_facts"]] * GROUP_SIZE)
        del sequences, inputs
        progress("generation_complete", group_index=group_index, seconds=seconds,
                 token_counts=token_counts)
    report["reward_passes"] = []
    for label in ("cold", "warm"):
        synchronize(torch, device)
        started = time.perf_counter()
        scored = reward.score(sources, completions, required_facts)
        synchronize(torch, device)
        seconds = time.perf_counter() - started
        assert_scores(scored)
        entry = {"label": label, "seconds": seconds, "completions_per_second": len(scored) / seconds,
                 "components": {callback.name: callback.calls[-1] for callback in callbacks},
                 "rows": scored, "memory": memory(torch, device)}
        report["reward_passes"].append(entry)
        write_json(args.output / "report.json", report)
        progress("reward_pass_complete", label=label, seconds=seconds,
                 hard_fails=sum(row["hard_fail"] for row in scored))
    cold_rows, warm_rows = [entry["rows"] for entry in report["reward_passes"]]
    report["repeat_max_abs_difference"] = max(abs(left[key] - right[key])
        for left, right in zip(cold_rows, warm_rows, strict=True)
        for key in ("reward", "style", "humanizer_probability", "fidelity", "mean_nll"))
    if report["repeat_max_abs_difference"] > 1e-6:
        raise ValueError("Repeated frozen reward scores disagree beyond 1e-6")
    report["groups"] = []
    for index, passage in enumerate(selected):
        rows = warm_rows[index * GROUP_SIZE:(index + 1) * GROUP_SIZE]
        rewards = [row["reward"] for row in rows]
        report["groups"].append({"id": passage["id"], "count": len(rows),
                                 "hard_fail_count": sum(row["hard_fail"] for row in rows),
                                 "reward_mean": statistics.mean(rewards),
                                 "reward_population_variance": statistics.pvariance(rewards),
                                 "reason_counts": dict(Counter(reason for row in rows
                                                               for reason in row["reasons"]))})
    controls = controlled_pairs()
    control_scores = reward.score([row[1] for row in controls], [row[2] for row in controls])
    assert_scores(control_scores)
    report["factual_controls"] = [{"case": pair[0], "factual_change": pair[3],
                                   "bge_gate_passed": score["fidelity"] >= config.min_fidelity,
                                   "bge_gate_false_pass": pair[3] and score["fidelity"] >= config.min_fidelity,
                                   "required_facts": [], "score": score}
                                  for pair, score in zip(controls, control_scores, strict=True)]
    write_json(args.output / "factual-control-texts.json", [
        {"case": pair[0], "source": pair[1], "completion": pair[2]} for pair in controls])
    if any(score["fidelity"] < 0.999 for pair, score in zip(controls, control_scores, strict=True)
           if not pair[3]):
        raise ValueError("Identical-text fidelity control was below 0.999")
    report["peak_memory"] = memory(torch, device)
    report["all_components_finite"] = True
    report["optimizer_updates"] = 0
    report["status"] = "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--critic", type=Path, required=True, help="Trained stage2 checkpoint directory")
    parser.add_argument("--data", type=Path, required=True, help="Internal EditLens JSONL")
    parser.add_argument("--output", type=Path, required=True, help="New directory under ignored runs/")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--groups", type=int, choices=(2, 3), default=2,
                        help="Number of source-disjoint validation passages; always G=6")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    args.critic, args.data, args.output = args.critic.resolve(), args.data.resolve(), args.output.resolve()
    if not args.output.is_relative_to(ROOT / "runs") or args.output.exists():
        parser.error("output must be a new directory inside the repository's ignored runs/")
    args.output.mkdir(parents=True)
    report = {"status": "started", "captured_at_utc": datetime.now(UTC).isoformat(),
              "critic_path": str(args.critic), "data_path": str(args.data), "device": args.device,
              "seed": args.seed, "groups_count": args.groups, "group_size": GROUP_SIZE,
              "actor": {"id": ACTOR_ID, "revision": ACTOR_REVISION},
              "reference": {"id": ACTOR_ID, "revision": ACTOR_REVISION, "separate_copy": True},
              "fidelity": {"id": FIDELITY_ID, "revision": FIDELITY_REVISION,
                           "pooling": "cls", "l2_normalized": True, "chunk_tokens": 256},
              "generation_config": {"enable_thinking": False, "max_new_tokens": 256,
                                    "temperature": 0.8, "top_p": 1.0, "top_k": 0},
              "limitations": [
                  "Frozen inference only. This does not measure full GRPO training memory or learning.",
                  "The 0.88 fidelity gate is experimental and is not a factual accuracy guarantee.",
                  "An empty required-facts list makes the explicit fact guard vacuous.",
                  "Humanizer reward weight is zero because the pilot has no positive supervision.",
                  "First reward pass is cold for scoring, after model loading and actor generation.",
                  "Warm scoring repeats the same completions once; no response cache is used.",
                  "Two or three internal source groups cannot establish rewrite quality.",
                  "Controlled number and negation edits are synthetic probes, not a factuality benchmark.",
                  "Research data remains subject to CC-BY-NC-SA-4.0 and original source terms.",
                  "A fixed seed does not guarantee identical generation across platforms or versions.",
              ]}
    started = time.perf_counter()
    try:
        run(args, report)
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        (args.output / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        write_json(args.output / "report.json", report)
        progress("profile_finished", status=report["status"], output=str(args.output),
                 error_type=report.get("error_type"))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
