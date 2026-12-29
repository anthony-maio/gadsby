import copy
import math
from pathlib import Path

import pytest
import torch
import trl
from transformers import AutoModelForCausalLM

from actor.data import build_actor_records
from actor.rewards import RewardConfig, RewriteReward
from actor.train import train_dpo, train_grpo, train_sft


SOURCE = "Alice keeps twelve green books in the small library near town."


def make_reward(*, fractions=None, humanizer=0.4, fidelity=0.95, nll=7.0, config=None):
    fractions = [0.1, 0.8] if fractions is None else fractions
    return RewriteReward(
        lambda texts: [{"window_ai_fractions": fractions, "humanizer_probability": humanizer} for _ in texts],
        lambda sources, outputs: [fidelity for _ in outputs],
        lambda outputs: [nll for _ in outputs], config=config,
    )


def assert_hard_failure(result):
    assert result["hard_fail"] is True
    assert result["reward"] == -2.0
    assert result["reasons"] and all(isinstance(reason, str) for reason in result["reasons"])


def test_reward_uses_worst_window_and_logs_all_components():
    result = make_reward().score([SOURCE], [SOURCE], [["Alice", "twelve"]])[0]
    assert set(result) >= {
        "reward", "unclipped_reward", "style", "humanizer_probability", "fidelity", "mean_nll",
        "length_ratio", "repetition", "facts_ok", "hard_fail", "reasons",
    }
    assert result["hard_fail"] is False
    assert result["style"] == pytest.approx(0.2)
    assert result["reward"] == pytest.approx(0.2 - 0.25 * 0.4 - 0.05 * 2)
    assert result["unclipped_reward"] == pytest.approx(result["reward"])
    assert result["humanizer_probability"] == 0.4
    assert result["fidelity"] == 0.95 and result["mean_nll"] == 7.0
    assert result["length_ratio"] == 1.0 and result["repetition"] == 0
    assert result["facts_ok"] is True and result["reasons"] == []


@pytest.mark.parametrize("completion", ["", "   ", "\ufffd", "abc\x00def", None])
def test_empty_and_malformed_outputs_fail_before_callbacks(completion):
    def forbidden(*args):
        pytest.fail("Malformed output reached a reward callback")
    result = RewriteReward(forbidden, forbidden, forbidden).score([SOURCE], [completion])[0]
    assert_hard_failure(result)
    assert result["unclipped_reward"] is None


@pytest.mark.parametrize("completion", ["Alice", " ".join(f"word{i}" for i in range(40))])
def test_length_guard_uses_word_counts(completion):
    result = make_reward().score([SOURCE], [completion])[0]
    assert_hard_failure(result)
    assert result["length_ratio"] == pytest.approx(len(completion.split()) / len(SOURCE.split()))


def test_missing_facts_and_fidelity_failures_override_style_bonus():
    missing = SOURCE.replace("twelve", "thirteen")
    result = make_reward(fractions=[0.0], humanizer=0, nll=0).score(
        [SOURCE], [missing], [["Alice", "twelve"]]
    )[0]
    assert_hard_failure(result)
    assert result["facts_ok"] is False
    assert_hard_failure(make_reward(fractions=[0.0], fidelity=0.87).score([SOURCE], [SOURCE])[0])


def test_fact_matching_normalizes_whitespace_and_case():
    output = "alice keeps TWELVE\n green books in the small library near town."
    result = make_reward().score([SOURCE], [output], [["ALICE", "twelve green"]])[0]
    assert result["hard_fail"] is False and result["facts_ok"] is True


def test_repeated_trigrams_are_measured_and_rejected():
    output = "one two three one two three one two three one two three"
    result = make_reward().score([SOURCE], [output])[0]
    assert_hard_failure(result)
    assert result["repetition"] == pytest.approx(7 / 10)


@pytest.mark.parametrize("kwargs", [
    {"fractions": [math.nan]}, {"fractions": [math.inf]}, {"fractions": [-0.1]},
    {"fractions": [1.1]}, {"fractions": []}, {"humanizer": math.nan},
    {"humanizer": 1.1}, {"fidelity": math.nan}, {"fidelity": 1.1},
    {"nll": math.inf}, {"nll": math.nan}, {"nll": -0.1},
])
def test_nonfinite_or_out_of_range_metrics_are_hard_failures(kwargs):
    result = make_reward(**kwargs).score([SOURCE], [SOURCE])[0]
    assert_hard_failure(result)
    assert result["unclipped_reward"] is None


@pytest.mark.parametrize("which", ["critic", "fidelity", "nll"])
def test_callback_length_mismatch_is_explicit(which):
    critic = lambda texts: [{"window_ai_fractions": [0.5], "humanizer_probability": 0.1} for _ in texts]
    fidelity = lambda sources, outputs: [0.95 for _ in outputs]
    nll = lambda outputs: [1.0 for _ in outputs]
    callbacks = {"critic": critic, "fidelity": fidelity, "nll": nll}
    callbacks[which] = lambda *args: []
    reward = RewriteReward(callbacks["critic"], callbacks["fidelity"], callbacks["nll"])
    with pytest.raises(ValueError):
        reward.score([SOURCE], [SOURCE])


@pytest.mark.parametrize("sources,outputs,facts", [
    ([SOURCE, SOURCE], [SOURCE], None), ([SOURCE], [SOURCE, SOURCE], None),
    ([SOURCE], [SOURCE], []), ([SOURCE], [SOURCE], [[], []]),
])
def test_input_length_mismatch_never_silently_zips(sources, outputs, facts):
    with pytest.raises(ValueError):
        make_reward().score(sources, outputs, facts)


@pytest.mark.parametrize("value", [-1.0, 0.0, math.nan, math.inf, -math.inf])
def test_failure_reward_must_be_finite_and_below_accepted_floor(value):
    with pytest.raises(ValueError):
        make_reward(config=RewardConfig(failure_reward=value))


@pytest.mark.parametrize("field", ["style_weight", "humanizer_weight", "nll_weight", "max_mean_nll"])
@pytest.mark.parametrize("value", [-1, math.nan, math.inf])
def test_reward_weights_and_nll_limit_are_finite_nonnegative(field, value):
    with pytest.raises(ValueError):
        make_reward(config=RewardConfig(**{field: value}))


def test_every_invalid_output_scores_below_even_extreme_valid_nll():
    valid = make_reward(nll=1e100).score([SOURCE], [SOURCE])[0]
    invalid = make_reward(nll=0).score([SOURCE], [""])[0]
    assert valid["hard_fail"] is False and valid["reward"] == -1
    assert math.isfinite(valid["unclipped_reward"]) and valid["unclipped_reward"] < -1
    assert invalid["reward"] < valid["reward"]
    boosted = make_reward(config=RewardConfig(style_weight=10), fractions=[0.0], humanizer=0, nll=0)
    result = boosted.score([SOURCE], [SOURCE])[0]
    assert result["reward"] == 1 and result["unclipped_reward"] == 10


def test_finite_inputs_that_overflow_formula_are_hard_failures():
    reward = make_reward(nll=1e308, config=RewardConfig(nll_weight=1e308))
    result = reward.score([SOURCE], [SOURCE])[0]
    assert_hard_failure(result)
    assert result["unclipped_reward"] is None


def test_builder_preserves_full_admission_metadata_and_facts(sample_factory):
    sample = sample_factory()
    sample["provenance"]["source_terms"] = ["Retain source attribution"]
    before = copy.deepcopy(sample)
    records = build_actor_records([sample])
    assert set(records) == {"sft", "dpo", "grpo"}
    for stage, rows in records.items():
        assert rows
        for row in rows:
            for key in ("id", "source_id", "group_id", "split", "required_facts", "provenance"):
                assert row[key] == sample[key]
            assert row["lane"] == sample["provenance"]["lane"]
            assert row["source"] == sample["text"] and isinstance(row["prompt"], str)
            candidates = [row["target"]] if stage == "sft" else [row["chosen"], row["rejected"]] if stage == "dpo" else []
            for candidate in candidates:
                assert all(fact.casefold() in candidate.casefold() for fact in sample["required_facts"])
            if stage == "dpo":
                assert row["chosen"] != row["rejected"] and row["preference_method"]
    records["sft"][0]["provenance"]["source_terms"].append("output mutation")
    assert sample == before


@pytest.mark.parametrize("change", [
    lambda s: s.update(split="test"),
    lambda s: s["provenance"].update(lane="research"),
    lambda s: s["provenance"].update(training_allowed=False),
    lambda s: s["provenance"].update(benchmark_only=True),
    lambda s: s["provenance"].update(source_license="All Rights Reserved"),
    lambda s: s["provenance"].pop("source_license"),
])
def test_builder_does_not_admit_disallowed_samples(sample_factory, change):
    sample = sample_factory()
    change(sample)
    try:
        records = build_actor_records([sample], split="train", lane="baseline")
    except ValueError:
        return
    assert all(not rows for rows in records.values())


def test_builder_cannot_admit_unrecoverable_reference_facts(sample_factory):
    sample = sample_factory(reference_text="Alice owns five hundred spaceships on Jupiter.")
    try:
        records = build_actor_records([sample])
    except ValueError:
        return
    assert all(row["target"] != sample["reference_text"] for row in records["sft"])
    assert all(row["chosen"] != sample["reference_text"] for row in records["dpo"])


@pytest.mark.parametrize("trainer", [train_sft, train_dpo, train_grpo])
@pytest.mark.parametrize("change", [
    lambda r: r.update(split="test"),
    lambda r: r.update(split="mining"),
    lambda r: r.update(lane="research"),
    lambda r: r["provenance"].update(lane="research"),
    lambda r: r["provenance"].update(benchmark_only=True),
    lambda r: r["provenance"].update(training_allowed=False),
    lambda r: r["provenance"].update(source_license="All Rights Reserved"),
    lambda r: r.pop("provenance"),
    lambda r: r.pop("split"),
])
def test_every_actor_trainer_rechecks_admission(trainer, change, actor_record, train_config, tmp_path):
    change(actor_record)
    args = [None, None, [actor_record]]
    if trainer is train_grpo:
        args.append(make_reward())
    with pytest.raises(ValueError, match=actor_record["id"]):
        trainer(*args, train_config, tmp_path)


@pytest.mark.parametrize("trainer", [train_sft, train_dpo, train_grpo])
def test_every_actor_trainer_requires_smoke_mode_for_fixtures(trainer, actor_record, train_config, tmp_path):
    train_config.pop("mode")
    args = [None, None, [actor_record]]
    if trainer is train_grpo:
        args.append(make_reward())
    with pytest.raises(ValueError, match=actor_record["id"]):
        trainer(*args, train_config, tmp_path)


@pytest.mark.parametrize("trainer", [train_sft, train_dpo])
def test_overlength_training_pairs_are_rejected_instead_of_truncated(
    trainer, actor_record, tokenizer, tiny_actor, train_config, tmp_path,
):
    actor_record["prompt"] = "alpha " * 200
    train_config["max_length"] = 32
    with pytest.raises(ValueError):
        trainer(tiny_actor, tokenizer, [actor_record], train_config, tmp_path)


@pytest.mark.integration
@pytest.mark.parametrize("stage,trainer,trl_class", [
    ("sft", train_sft, trl.SFTTrainer), ("dpo", train_dpo, trl.DPOTrainer),
    ("grpo", train_grpo, trl.GRPOTrainer),
])
def test_real_trl_step_changes_actor_and_checkpoint_reloads(
    stage, trainer, trl_class, tiny_actor, tokenizer, actor_record, train_config, tmp_path, monkeypatch,
):
    called = []
    original_train = trl_class.train
    def tracked_train(self, *args, **kwargs):
        called.append(type(self).__name__)
        return original_train(self, *args, **kwargs)
    monkeypatch.setattr(trl_class, "train", tracked_train)
    before = {name: p.detach().clone() for name, p in tiny_actor.named_parameters()}
    arguments = [tiny_actor, tokenizer, [actor_record]]
    kwargs = {}
    reference = None
    if stage == "dpo":
        reference = copy.deepcopy(tiny_actor)
        reference_before = {name: p.detach().clone() for name, p in reference.named_parameters()}
        kwargs["reference_model"] = reference
    if stage == "grpo":
        train_config.update(num_generations=6, max_new_tokens=8, per_device_train_batch_size=6)
        actor_record["required_facts"] = []
        reward = RewriteReward(
            lambda texts: [{"window_ai_fractions": [0.1 + (i % 6) * 0.1], "humanizer_probability": 0.0}
                           for i, _ in enumerate(texts)],
            lambda sources, outputs: [1.0] * len(outputs),
            lambda outputs: [1.0] * len(outputs),
            config=RewardConfig(min_length_ratio=0.01, max_length_ratio=100,
                                min_fidelity=0.0, repetition_limit=1.0),
        )
        arguments.append(reward)
    # Real generated examples may enter ordinary training; fixture is the smoke boundary.
    if stage == "sft":
        actor_record["provenance"].update(fixture=False, synthetic=True)
        train_config["mode"] = "train"
    report = trainer(*arguments, train_config, tmp_path / stage, **kwargs)
    assert called, "The installed TRL trainer never ran"
    assert report["steps"] >= 1 and report["finite_gradients"]
    assert report["parameters_changed"] and report["reloaded"]
    assert all(math.isfinite(report[name]) for name in ("initial_loss", "final_loss"))
    assert any(not torch.equal(before[name], p.detach()) for name, p in tiny_actor.named_parameters())
    assert report["seed"] == 17 and report["data_ids"] == [actor_record["id"]]
    assert report["model_origin"] == "random"
    checkpoint = Path(report["checkpoint_dir"])
    assert checkpoint.is_dir()
    loaded = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    tiny_actor.eval()
    inputs = tokenizer("alpha beta gamma", return_tensors="pt")
    inputs.pop("token_type_ids", None)
    with torch.inference_mode():
        expected = tiny_actor(**inputs).logits
        actual = loaded(**inputs).logits
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    if reference is not None:
        assert all(torch.equal(reference_before[name], p.detach()) for name, p in reference.named_parameters())
        assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in reference.parameters())
    if stage == "grpo":
        assert report["group_size"] == 6 and report["completion_count"] >= 6
        assert report["group_reward_std"] > 0 and report["all_groups_equal"] is False
