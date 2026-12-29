"""A small, offline engineering run with measured updates at every stage."""

import copy
import time
import traceback
from collections import Counter
from pathlib import Path

import torch

from cli.artifacts import save_score, write_json
from cli.modeling import CriticCallback, ReferenceNLL, make_tiny_models


def _gradient_isolation(model, tokenizer, sample):
    from critic.windows import collate_windows, make_windows

    batch = collate_windows(make_windows(sample, tokenizer, window_size=64, stride=32),
                            tokenizer.pad_token_id)
    model.zero_grad(set_to_none=True)
    logits = model(**{key: batch[key] for key in (
        "input_ids", "attention_mask", "special_tokens_mask", "supervision_mask")})
    loss = torch.nn.functional.cross_entropy(logits["humanizer_logits"], batch["humanizer_labels"])
    loss.backward()
    gradients = {}
    for name, module in (("backbone", model.backbone), ("token", model.token_head),
                         ("segment", model.segment_head), ("mixed", model.mixed_head),
                         ("humanizer", model.humanizer_head)):
        gradients[name] = sum(float(p.grad.detach().abs().sum())
                              for p in module.parameters() if p.grad is not None)
    isolated = gradients["humanizer"] > 0 and all(
        gradients[name] == 0 for name in ("backbone", "token", "segment", "mixed"))
    model.zero_grad(set_to_none=True)
    if not isolated:
        raise RuntimeError("Isolated humanizer loss leaked gradients into another head or backbone")
    return {"passed": isolated, "loss": float(loss.detach()), "gradient_abs_sums": gradients,
            "measurement": "Backward from humanizer cross entropy alone before critic freezing."}


def _reload_actor(model, tokenizer, checkpoint, text):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    reloaded = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True)
    loaded_tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    batch = tokenizer(text, return_tensors="pt")
    batch = {key: batch[key] for key in ("input_ids", "attention_mask")}
    model.eval()
    reloaded.eval()
    with torch.inference_mode():
        expected, actual = model(**batch).logits, reloaded(**batch).logits
    maximum = float((expected - actual).abs().max())
    equal = tokenizer(text)["input_ids"] == loaded_tokenizer(text)["input_ids"]
    if not torch.allclose(expected, actual, atol=1e-6, rtol=1e-5) or not equal:
        raise RuntimeError("Reloaded actor does not reproduce logits and tokenization")
    reloaded.model_origin = getattr(model, "model_origin", "random")
    return reloaded, loaded_tokenizer, {"max_abs_logit_error": maximum,
                                      "tokenizer_equal": equal, "passed": True}


def _reward_attacks(critic):
    from actor.rewards import RewriteReward

    source = "Alice keeps twelve green books in the small library near town."
    # Controlled callback values exercise each gate independently. These are not
    # semantic-model measurements and are named as such in the resulting report.
    reward = RewriteReward(critic, lambda sources, outputs: [
        0.1 if "unrelated" in output else 1.0 for output in outputs],
        lambda outputs: [1.0] * len(outputs))
    cases = [
        ("empty", ""), ("too_short", "Alice twelve"),
        ("repeated", " ".join([source] * 6)),
        ("changed_fact", source.replace("twelve", "thirteen")),
        ("unicode_control", source + "\u200b"),
        ("low_fidelity", "Alice twelve unrelated unrelated unrelated details keep flowing near town."),
    ]
    results = []
    for name, output in cases:
        result = reward.score([source], [output], [["Alice", "twelve"]])[0]
        result.update(attack=name, callback_origin="synthetic gate-isolation fidelity/NLL; trained critic")
        results.append(result)
    if not all(row["hard_fail"] and row["reward"] == -2.0 for row in results):
        raise RuntimeError("A default reward guard accepted an adversarial fixture")
    return results


def _peak_memory():
    try:
        import resource

        # Linux reports KiB, which is the supported smoke runtime.
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"process_peak_rss_bytes": int(peak * (1 if sys.platform == "darwin" else 1024)),
                "memory_scope": "Lifetime peak resident process memory, not incremental stage memory."}
    except ImportError:
        return {"process_peak_rss_bytes": None,
                "memory_scope": "resource.getrusage unavailable on this platform."}


def run_smoke(config, output_dir):
    """Run all four actual trainers; any failed check leaves a failed manifest."""
    from actor.data import build_actor_records
    from actor.rewards import RewardConfig, RewriteReward
    from actor.train import train_dpo, train_grpo, train_sft
    from critic.inference import predict_text
    from critic.train import load_critic, train_critic
    from data_pipeline.fixtures import make_smoke_samples
    from data_pipeline.schema import assert_split_isolation, validate_sample, write_jsonl

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "failed", "sample_count": 0, "split_counts": {}, "stages": {},
        "gradient_isolation": {}, "reload_checks": {}, "reward_attacks": [],
        "grpo_profile": {}, "limitations": [
            "All 200 records are artificial fixtures. No detection or rewrite quality is established.",
            "Both models start with random weights; one-step updates only check engineering paths.",
            "Critic probabilities are uncalibrated. No provenance score establishes authorship.",
            ("GRPO uses synthetic fidelity=1, relaxed length/repetition gates and no required facts. "
             "These explicit smoke settings only test a nonconstant policy update."),
            "Reward attacks use default guards and synthetic gate-isolation fidelity/NLL callbacks.",
            "CPU measurements do not estimate pretrained GPU training throughput or memory.",
        ],
    }
    started = time.perf_counter()
    try:
        if config.get("mode") != "smoke" or config.get("device", "cpu") != "cpu":
            raise ValueError("The offline smoke requires mode=smoke and device=cpu")
        if config.get("sample_count", 200) != 200:
            raise ValueError("The smoke contract requires exactly 200 records")
        torch.set_num_threads(int(config.get("cpu_threads", 1)))
        seed = int(config.get("seed", 17))
        samples = make_smoke_samples(200, seed=seed)
        for sample in samples:
            validate_sample(sample)
        assert_split_isolation(samples)
        write_jsonl(samples, output / "data.jsonl")
        report.update(sample_count=len(samples), split_counts=dict(Counter(s["split"] for s in samples)),
                      group_count=len({s["group_id"] for s in samples}),
                      provenance_validated=True, fixture=True, model_origin="random")
        train = [sample for sample in samples if sample["split"] == "train"]
        critic, actor, tokenizer = make_tiny_models(samples, seed=seed)
        base = {"max_steps": 1, "learning_rate": 0.001, "max_length": 192, "seed": seed,
                "device": "cpu", "lane": "baseline", "mode": "smoke",
                "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1,
                "model_origin": "random"}
        base.update(config.get("training", {}))
        if base["mode"] != "smoke" or base["device"] != "cpu":
            raise ValueError("Smoke training overrides must retain mode=smoke and device=cpu")
        critic_config = base | {"stage": "stage2", "window_size": 64, "stride": 32}
        critic_config.update(config.get("critic", {}))
        report["stages"]["critic"] = train_critic(critic, tokenizer, train, critic_config,
                                                    output / "critic")
        report["gradient_isolation"] = _gradient_isolation(critic, tokenizer, train[0])
        loaded, critic_tokenizer, metadata = load_critic(output / "critic")
        expected = predict_text(critic, tokenizer, train[0]["text"], window_size=64, stride=32)
        actual = predict_text(loaded, critic_tokenizer, train[0]["text"], window_size=64, stride=32)
        delta = max(abs(a - b) for a, b in zip(expected["window_ai_fractions"],
                                               actual["window_ai_fractions"], strict=True))
        if delta > 1e-6:
            raise RuntimeError("Critic score changed after reload")
        report["reload_checks"]["critic"] = {"max_abs_fraction_error": delta, "passed": True}
        critic_fn = CriticCallback(loaded, critic_tokenizer, window_size=metadata["window_size"],
                                   stride=metadata["stride"], repeat2=metadata["repeat2"])
        records = build_actor_records(samples, lane="baseline")
        for stage, trainer in (("sft", train_sft), ("dpo", train_dpo)):
            stage_config = base | config.get(stage, {})
            report["stages"][stage] = trainer(actor, tokenizer, records[stage], stage_config,
                                               output / stage)
            actor, tokenizer, comparison = _reload_actor(actor, tokenizer, output / stage,
                                                         records[stage][0]["prompt"])
            report["reload_checks"][stage] = comparison
        reference = copy.deepcopy(actor)
        reward = RewriteReward(critic_fn, lambda sources, outputs: [1.0] * len(outputs),
                               ReferenceNLL(reference, tokenizer),
                               RewardConfig(min_length_ratio=0, max_length_ratio=100,
                                            min_fidelity=0, repetition_limit=1))
        grpo_records = copy.deepcopy(records["grpo"])
        for record in grpo_records:
            record["required_facts"] = []
        grpo_config = base | {
            "num_generations": 6, "max_new_tokens": 12, "per_device_train_batch_size": 6,
            "generation_kwargs": {"min_new_tokens": 8, "suppress_tokens": tokenizer.all_special_ids},
            "reward_callback_origin": "trained smoke critic; synthetic fidelity=1; frozen actor NLL; "
                                      "smoke-only relaxed length/repetition and no fact gates",
        } | config.get("grpo", {})
        stage_started = time.perf_counter()
        report["stages"]["grpo"] = train_grpo(actor, tokenizer, grpo_records, reward, grpo_config,
                                                output / "grpo")
        report["grpo_profile"] = {"wall_seconds": time.perf_counter() - stage_started,
                                  "device": "cpu", "num_generations": 6,
                                  "cpu_threads": torch.get_num_threads(), **_peak_memory()}
        actor, tokenizer, comparison = _reload_actor(actor, tokenizer, output / "grpo",
                                                     records["grpo"][0]["prompt"])
        report["reload_checks"]["grpo"] = comparison
        grpo = report["stages"]["grpo"]
        if (grpo["group_size"] != 6 or grpo["group_reward_std"] <= 0
                or grpo["all_groups_equal"] or not grpo["parameters_changed"]):
            raise RuntimeError("GRPO did not show six-way nonconstant rewards and a policy update")
        report["reward_attacks"] = _reward_attacks(critic_fn)
        mining = [sample for sample in samples if sample["split"] == "mining"]
        write_json(output / "mining-scores.json", {
            sample["id"]: critic_fn([sample["text"]])[0]["max_window_ai_fraction"] for sample in mining})
        save_score(output / "example-score", actual)
        report["status"] = "passed"
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        (output / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        report["wall_seconds"] = time.perf_counter() - started
        write_json(output / "manifest.json", report)
    return report
