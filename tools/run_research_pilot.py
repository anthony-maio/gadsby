"""Run finite pretrained critic stages and internal, source-disjoint evaluation.

Scores are uncalibrated expected AI fractions. Edited-text agreement measures
fit to a weak lexical proxy, not token authorship. No actor reward is admitted.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TYPES = ("human_written", "ai_generated", "ai_edited")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def progress(event, **fields):
    print(json.dumps({"event": event, "utc": datetime.now(UTC).isoformat(), **fields},
                     allow_nan=False), flush=True)


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def binary_metrics(rows, threshold=0.5):
    humans = [row["score"] for row in rows if row["text_type"] == "human_written"]
    generated = [row["score"] for row in rows if row["text_type"] == "ai_generated"]
    fp = sum(score >= threshold for score in humans)
    tp = sum(score >= threshold for score in generated)
    auc = (sum((positive > negative) + 0.5 * (positive == negative)
               for positive in generated for negative in humans) / (len(generated) * len(humans))
           if humans and generated else None)
    return {"human_count": len(humans), "generated_count": len(generated), "auroc": auc,
            "threshold": threshold, "confusion": {"tp": tp, "fp": fp,
            "tn": len(humans) - fp, "fn": len(generated) - tp},
            "fpr": fp / len(humans) if humans else None,
            "tpr": tp / len(generated) if generated else None,
            "fpr_wilson_95": wilson(fp, len(humans)),
            "interval_unit": "human rows; not a group-clustered confidence interval"}


def fit_threshold(rows, target):
    binary = [row for row in rows if row["text_type"] in TYPES[:2]]
    if not all(any(row["text_type"] == kind for row in binary) for kind in TYPES[:2]):
        raise ValueError("Calibration requires both human-written and generated records")
    if not 0 <= target < 1:
        raise ValueError("calibration_fpr_target must be in [0, 1)")
    scores = {row["score"] for row in binary}
    candidates = scores | {math.nextafter(max(scores), math.inf)}
    eligible = [binary_metrics(binary, value) for value in sorted(candidates)]
    eligible = [metric for metric in eligible if metric["fpr"] <= target]
    chosen = max(eligible, key=lambda item: (item["tpr"], -item["fpr"], item["threshold"]))
    return {"threshold": chosen["threshold"], "target_empirical_fpr": target,
            "selection_rule": "maximize calibration TPR subject to empirical FPR target; "
                              "ties prefer lower FPR then higher threshold",
            "fit_split": "calibration", "fit_types": list(TYPES[:2]),
            "calibration_metrics": chosen, "frozen_before_test": True,
            "limitation": "Small calibration counts do not establish the target population FPR."}


def score_summary(values):
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    def quantile(q):
        position = (len(ordered) - 1) * q
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return {"count": len(values), "mean": sum(values) / len(values), "min": ordered[0],
            "p10": quantile(.1), "median": quantile(.5), "p90": quantile(.9), "max": ordered[-1]}


def summarize(rows, threshold=0.5):
    groups = defaultdict(list)
    for row in rows:
        for category, value in (("type", row["text_type"]), ("source", row["source"]),
                                ("word_length", row["word_length_bucket"])):
            groups[(category, value)].append(row)
    result = {"row_count": len(rows), "binary": binary_metrics(rows, threshold),
              "by_type": {}, "by_source": {}, "by_word_length": {}}
    for (category, value), members in sorted(groups.items()):
        result[f"by_{category}"][value] = {
            "counts_by_type": dict(Counter(row["text_type"] for row in members)),
            "scores_by_type": {kind: score_summary([row["score"] for row in members
                                                    if row["text_type"] == kind]) for kind in TYPES},
            "binary": binary_metrics(members, threshold)}
    edited = [row for row in rows if row["text_type"] == "ai_edited"]
    token_count = sum(row.get("weak_proxy_tokens", 0) for row in edited)
    result["edited_diagnostics"] = {
        "count": len(edited), "weak_proxy_tokens": token_count,
        "weak_proxy_token_agreement": (sum(row.get("weak_proxy_tokens_correct", 0)
                                            for row in edited) / token_count if token_count else None),
        "label_semantics": "weak lexical alignment, confidence 0.6; edit-operation proxy",
        "limitation": "Agreement does not establish ground-truth token attribution."}
    return result


def weak_proxy_agreement(sample, prediction, tokenizer):
    # Re-tokenize once without window overlap. Compare majority proxy labels with
    # the mean stitched probabilities within each content token's character span.
    labels = [-1] * len(sample["text"])
    names = {"human": 0, "assisted": 1, "generated": 2}
    for span in sample["spans"]:
        labels[span["start"]:span["end"]] = [names.get(span["label"], -1)] * (
            span["end"] - span["start"])
    offsets = tokenizer(sample["text"], add_special_tokens=False,
                        return_offsets_mapping=True)["offset_mapping"]
    probabilities = prediction["character_probabilities"]
    counts = prediction["character_observation_counts"]
    correct = total = 0
    for start, end in offsets:
        positions = [index for index in range(start, end) if not sample["text"][index].isspace()
                     and labels[index] >= 0 and counts[index] > 0]
        if not positions:
            continue
        expected = Counter(labels[index] for index in positions).most_common(1)[0][0]
        actual = max(range(3), key=lambda label: sum(probabilities[index][label] for index in positions))
        correct += expected == actual
        total += 1
    return correct, total


def evaluate(model, tokenizer, samples, config, output, name):
    import torch

    from critic.inference import predict_text

    rows = []
    started = time.monotonic()
    path = output / f"{name}-predictions.jsonl"
    progress("evaluation_started", name=name, row_count=len(samples))
    with path.open("w", encoding="utf-8") as handle:
        for index, sample in enumerate(samples):
            device = torch.device(config["device"])
            precision = (torch.autocast(device.type, dtype=torch.bfloat16)
                         if config.get("bf16") else nullcontext())
            with precision:
                prediction = predict_text(model, tokenizer, sample["text"],
                                          window_size=config["window_size"], stride=config["stride"],
                                          repeat2=config["repeat2"], device=config["device"])
            score = prediction["max_window_ai_fraction"]
            if not math.isfinite(score) or prediction["coverage_fraction"] < 1:
                raise ValueError("Evaluation produced nonfinite scores or incomplete coverage")
            words = len(sample["text"].split())
            metadata = sample["editlens"]
            row = {"id": sample["id"], "group_id": sample["group_id"], "split": sample["split"],
                   "text_type": metadata["text_type"], "source": metadata["source"],
                   "word_count": words, "character_count": len(sample["text"]),
                   "word_length_bucket": "50-199" if words < 200 else "200-399" if words < 400 else "400-800",
                   "score": score, "coverage_fraction": prediction["coverage_fraction"]}
            if metadata["text_type"] == "ai_edited":
                correct, total = weak_proxy_agreement(sample, prediction, tokenizer)
                row.update(weak_proxy_tokens_correct=correct, weak_proxy_tokens=total)
            rows.append(row)
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            if (index + 1) % 25 == 0 or index + 1 == len(samples):
                progress("evaluation_progress", name=name, completed=index + 1, total=len(samples))
    report = summarize(rows)
    report["wall_seconds"] = time.monotonic() - started
    report["default_threshold_role"] = "fixed 0.5 diagnostic; not fitted or a deployment threshold"
    write_json(output / f"{name}-metrics.json", report)
    return rows, report


def metric_self_test():
    rows = [{"text_type": kind, "score": score} for kind, score in
            [("human_written", .1), ("human_written", .2),
             ("ai_generated", .8), ("ai_generated", .9)]]
    metric = binary_metrics(rows)
    assert metric["auroc"] == 1 and metric["confusion"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}
    assert binary_metrics([{"text_type": "human_written", "score": .5},
                           {"text_type": "ai_generated", "score": .5}])["auroc"] == .5
    assert binary_metrics([])["auroc"] is None and wilson(0, 0) is None
    assert abs(wilson(0, 100)[1] - .03699349820698568) < 1e-12
    fitted = fit_threshold(rows, .01)
    assert fitted == fit_threshold(list(reversed(rows)), .01)
    assert fitted["calibration_metrics"]["tpr"] == 1
    assert fit_threshold(rows + [{"text_type": "ai_edited", "score": 1}], .01) == fitted
    progress("metric_self_test_passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research-pilot.yaml")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/research-pilot")
    parser.add_argument("--stage1-steps", type=int)
    parser.add_argument("--stage2-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--self-test-metrics", action="store_true")
    args = parser.parse_args()
    if args.self_test_metrics:
        metric_self_test()
        return
    import yaml
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for name, value in (("stage1_steps", args.stage1_steps), ("stage2_steps", args.stage2_steps),
                        ("per_device_train_batch_size", args.batch_size), ("device", args.device)):
        if value is not None:
            config[name] = value
    for name in ("stage1_steps", "stage2_steps", "per_device_train_batch_size"):
        if type(config[name]) is not int or config[name] <= 0:
            parser.error(f"{name} must be a positive integer")
    if config.get("lane") != "research" or config.get("mode") != "train":
        parser.error("Pilot requires lane=research and mode=train")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "status.json").exists():
        parser.error("Output already contains a pilot; use a fresh output directory")
    started = time.monotonic()
    status = {"status": "running", "started_at_utc": datetime.now(UTC).isoformat(),
              "config": config, "completed_stages": []}
    write_json(args.output / "status.json", status)
    try:
        import torch
        from transformers import AutoConfig, AutoTokenizer

        from critic.model import GadsbyCritic
        from critic.train import train_critic
        from data_pipeline.schema import read_jsonl, validate_training_provenance

        torch.set_num_threads(config.get("cpu_threads", 4))
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        if config["device"].startswith("cuda"):
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA with BF16 support is required")
            torch.cuda.manual_seed_all(config["seed"])
            torch.cuda.reset_peak_memory_stats()
        data_path = (args.data or ROOT / config["data_path"]).resolve()
        samples = read_jsonl(data_path)
        for sample in samples:
            validate_training_provenance(sample["provenance"], lane="research", sample_id=sample["id"])
            if sample["provenance"]["fixture"] or sample["editlens"]["text_type"] not in TYPES:
                raise ValueError("Pilot requires nonfixture EditLens records with recognized types")
            if sample["editlens"].get("upstream_split") != "train":
                raise ValueError("Pilot only admits original EditLens train records")
        groups = len({sample["group_id"] for sample in samples})
        if groups < config["minimum_groups"]:
            raise ValueError("Pilot has fewer source groups than configured")
        splits = {name: [sample for sample in samples if sample["split"] == name]
                  for name in ("train", "validation", "calibration", "mining", "test")}
        if any(not rows for rows in splits.values()):
            raise ValueError("Every internal partition must contain records")
        for name in ("validation", "calibration", "test"):
            if not all(any(row["editlens"]["text_type"] == kind for row in splits[name])
                       for kind in TYPES[:2]):
                raise ValueError("Held-out binary evaluation requires both classes")
        metadata = {"lane": "research", "group_count": groups, "row_count": len(samples),
                    "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                    "data_revisions": sorted({sample["editlens"]["revision"] for sample in samples}),
                    "split_counts": {name: len(rows) for name, rows in splits.items()},
                    "source_split_counts": {name: dict(Counter(row["editlens"]["source"] for row in rows))
                                            for name, rows in splits.items()},
                    "humanizer_positive_count": sum(bool(row["provenance"]["humanizer_applied"])
                                                    for row in samples),
                    "humanizer_reward_valid": False, "probabilities_calibrated": False,
                    "score_definition": "expected_ai_fraction_v1; maximum over windows",
                    "initial_head_state": "random, seeded before initialization; not a pretrained detector",
                    "external_benchmarks_used": False, "parameter_dtype": "float32",
                    "autocast_dtype": "bfloat16" if config["bf16"] else "float32",
                    "optimizer": "AdamW, FP32 state, foreach=False", "attention": "sdpa",
                    "python": sys.version, "platform": platform.platform(),
                    "versions": {name: importlib.metadata.version(name) for name in
                                 ("torch", "transformers", "tokenizers", "safetensors", "numpy")}}
        if metadata["humanizer_positive_count"]:
            raise ValueError("This pilot profile assumes no humanizer positives")
        if config["device"].startswith("cuda"):
            free, total = torch.cuda.mem_get_info()
            metadata["gpu"] = {"name": torch.cuda.get_device_name(), "total_bytes": total,
                               "free_bytes_before": free, "cuda_build": torch.version.cuda,
                               "compute_capability": list(torch.cuda.get_device_capability())}
        else:
            metadata["gpu"] = None
        write_json(args.output / "metadata.json", metadata)
        progress("loading_pretrained_backbone", model=config["model"])
        reference, revision = config["model"]["id"], config["model"]["revision"]
        backbone_config = AutoConfig.from_pretrained(reference, revision=revision,
                                                     trust_remote_code=False, token=False)
        backbone_config.reference_compile = False
        backbone_config._attn_implementation = "sdpa"
        tokenizer = AutoTokenizer.from_pretrained(reference, revision=revision, use_fast=True,
                                                  trust_remote_code=False, token=False)
        model = GadsbyCritic.from_pretrained(reference, revision=revision, pooling=config["pooling"],
                                            config=backbone_config, attn_implementation="sdpa",
                                            dtype=torch.float32, token=False)
        if not tokenizer.is_fast or any(p.dtype != torch.float32 for p in model.parameters()):
            raise RuntimeError("Pilot requires a fast tokenizer and FP32 master parameters")
        metadata.update(model_origin=model.model_origin, model_revision=model.model_revision)
        write_json(args.output / "metadata.json", metadata)
        _, initial = evaluate(model, tokenizer, splits["validation"], config, args.output,
                              "initial-validation")
        reports = {"initial_validation": initial}
        for stage in ("stage1", "stage2"):
            status["active_stage"] = stage
            write_json(args.output / "status.json", status)
            progress("training_started", stage=stage, steps=config[f"{stage}_steps"])
            stage_started = time.monotonic()
            stage_config = config | {"stage": stage, "max_steps": config[f"{stage}_steps"],
                                     "loss_weights": {"humanizer": 0.0}}
            reports[stage] = train_critic(model, tokenizer, splits["train"], stage_config,
                                          args.output / "checkpoints" / stage)
            reports[stage]["wall_seconds"] = time.monotonic() - stage_started
            status["completed_stages"].append(stage)
            write_json(args.output / "status.json", status)
            progress("training_completed", stage=stage, wall_seconds=reports[stage]["wall_seconds"],
                     final_loss=reports[stage]["final_loss"])
            _, reports[f"{stage}_validation"] = evaluate(
                model, tokenizer, splits["validation"], config, args.output, f"{stage}-validation")
            write_json(args.output / "report.json", reports)
        calibration, _ = evaluate(model, tokenizer, splits["calibration"], config,
                                  args.output, "stage2-calibration")
        threshold = fit_threshold(calibration, config["calibration_fpr_target"])
        write_json(args.output / "frozen-threshold.json", threshold)
        progress("threshold_frozen", threshold=threshold["threshold"])
        test, _ = evaluate(model, tokenizer, splits["test"], config, args.output, "stage2-test")
        reports["calibration"] = summarize(calibration, threshold["threshold"])
        reports["internal_test"] = summarize(test, threshold["threshold"])
        reports["threshold"] = threshold
        reports["limitations"] = [
            "Internal held-out groups from the original training corpus; no external validation.",
            "Edited labels are weak lexical proxies and do not establish token authorship.",
            "Humanizer positives are absent; the humanizer head and reward remain disabled.",
            "These detector scores do not admit DPO preferences or inverse-edit SFT pairs.",
            "Threshold selection controls empirical calibration FPR, not population FPR."]
        write_json(args.output / "report.json", reports)
        status["status"] = "passed"
    except Exception as error:
        status.update(status="failed", error_type=type(error).__name__)
        progress("pilot_failed", error_type=type(error).__name__)
        raise
    finally:
        status["wall_seconds"] = time.monotonic() - started
        if "torch" in locals() and torch.cuda.is_available():
            status["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            status["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(args.output / "status.json", status)
        progress("pilot_finished", **status)


if __name__ == "__main__":
    main()
