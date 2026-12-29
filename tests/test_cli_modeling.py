from collections import Counter
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from cli.modeling import ChunkedFidelity, ReferenceNLL


REVISION = "1234567890abcdef1234567890abcdef12345678"
MODEL_ID = "local-tests/bge-fixture"


class KnownCLSBackbone(torch.nn.Module):
    """CLS directions differ while every content embedding is identical."""

    def __init__(self, tokenizer):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(hidden_size=2, max_position_embeddings=64)
        self.tokenizer = tokenizer
        self.calls = []

    def forward(self, input_ids, attention_mask=None, **kwargs):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        hidden = torch.ones((*input_ids.shape, 2), device=input_ids.device) + self.anchor * 0
        for row, mask, states in zip(input_ids, attention_mask, hidden, strict=True):
            content = [int(token) for token, active in zip(row, mask, strict=True)
                       if active and int(token) not in self.tokenizer.all_special_ids]
            self.calls.append({
                "content": content, "length": len(row), "training": self.training,
                "grad_enabled": torch.is_grad_enabled(),
            })
            if self.tokenizer.convert_tokens_to_ids("beta") in content:
                direction = [0.0, 4.0]
            elif self.tokenizer.convert_tokens_to_ids("gamma") in content:
                direction = [3.0, 4.0]
            else:
                direction = [3.0, 0.0]
            states[0] = torch.tensor(direction, device=states.device)
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.fixture
def fidelity_loader(monkeypatch, tokenizer):
    backbone = KnownCLSBackbone(tokenizer)
    loads = []

    def load_tokenizer(*args, **kwargs):
        loads.append(("tokenizer", args, kwargs))
        return tokenizer

    def load_model(*args, **kwargs):
        loads.append(("model", args, kwargs))
        return backbone

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(AutoModel, "from_pretrained", load_model)
    return backbone, loads


def make_fidelity(**kwargs):
    return ChunkedFidelity(MODEL_ID, revision=REVISION, device="cpu", max_length=6,
                           local_files_only=True, **kwargs)


def test_fidelity_loads_the_pinned_local_revision_and_freezes_models(fidelity_loader):
    model, loads = fidelity_loader
    fidelity = make_fidelity()
    assert fidelity(["alpha"], ["gamma"]) == pytest.approx([0.6], abs=1e-6)
    assert {kind for kind, _, _ in loads} == {"tokenizer", "model"}
    for _, args, kwargs in loads:
        model_id = args[0] if args else kwargs.get("pretrained_model_name_or_path")
        assert model_id == MODEL_ID
        assert kwargs["revision"] == REVISION and kwargs["local_files_only"] is True
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert model.calls and all(not call["training"] and not call["grad_enabled"] for call in model.calls)


def test_fidelity_uses_normalized_cls_instead_of_content_mean(fidelity_loader):
    fidelity = make_fidelity(pooling="cls")
    # CLS vectors [3, 0] and [3, 4] have cosine .6; content means are identical.
    scores = fidelity(["alpha", "gamma", "beta"], ["gamma", "alpha", "beta"])
    assert scores == pytest.approx([0.6, 0.6, 1.0], abs=1e-6)


def test_fidelity_scores_last_partial_chunk_and_uses_aligned_minimum(fidelity_loader, tokenizer):
    model, _ = fidelity_loader
    fidelity = make_fidelity(pooling="cls")
    score = fidelity(["alpha alpha alpha alpha beta"], ["alpha alpha alpha alpha gamma"])
    # The first aligned chunks match. The final one-token chunks have cosine .8.
    assert score == pytest.approx([0.8], abs=1e-6)
    assert model.calls and all(call["length"] <= 6 for call in model.calls)
    alpha = tokenizer.convert_tokens_to_ids("alpha")
    beta = tokenizer.convert_tokens_to_ids("beta")
    gamma = tokenizer.convert_tokens_to_ids("gamma")
    observed_chunks = Counter(tuple(call["content"]) for call in model.calls)
    assert observed_chunks == {(alpha, alpha, alpha, alpha): 2, (beta,): 1, (gamma,): 1}


def test_fidelity_unequal_chunk_counts_are_zero(fidelity_loader):
    fidelity = make_fidelity(pooling="cls")
    assert fidelity(["alpha alpha alpha alpha beta"], ["alpha alpha alpha alpha"]) == [0.0]
    assert fidelity(["alpha alpha alpha alpha"], ["alpha alpha alpha alpha beta"]) == [0.0]


def test_fidelity_does_not_silently_zip_mismatched_inputs(fidelity_loader):
    fidelity = make_fidelity()
    with pytest.raises(ValueError):
        fidelity(["alpha", "beta"], ["gamma"])


def capture_lm_calls(monkeypatch, model):
    calls = []
    original_forward = model.forward

    def traced_forward(*args, **kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        mask = kwargs.get("attention_mask", torch.ones_like(ids))
        output = original_forward(*args, **kwargs)
        calls.append({
            "input_ids": ids.detach().clone(), "attention_mask": mask.detach().clone(),
            "logits": output.logits.detach().clone(), "training": model.training,
            "grad_enabled": torch.is_grad_enabled(),
        })
        return output

    monkeypatch.setattr(model, "forward", traced_forward)
    return calls


def manual_completion_nll(call, special_ids):
    labels = call["input_ids"][:, 1:]
    valid = call["attention_mask"][:, 1:].bool()
    for special_id in special_ids:
        valid &= labels != special_id
    token_losses = F.cross_entropy(call["logits"][:, :-1].transpose(1, 2), labels, reduction="none")
    assert valid.any(dim=1).all()
    return [(losses[mask].mean()).item() for losses, mask in zip(token_losses, valid, strict=True)]


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_reference_nll_matches_manual_shifted_loss_without_special_or_padding_targets(
    tiny_actor, tokenizer, monkeypatch, padding_side,
):
    tokenizer.padding_side = padding_side
    before = {name: parameter.detach().clone() for name, parameter in tiny_actor.named_parameters()}
    calls = capture_lm_calls(monkeypatch, tiny_actor)
    nll = ReferenceNLL(tiny_actor, tokenizer, device="cpu")
    outputs = ["alpha [SEP] beta [PAD] gamma", "alpha beta"]
    scores = nll(outputs)
    expected = [score for call in calls for score in manual_completion_nll(call, tokenizer.all_special_ids)]
    assert len(scores) == len(outputs)
    assert scores == pytest.approx(expected, abs=1e-6)
    assert all(torch.isfinite(torch.tensor(score)) and score >= 0 for score in scores)
    assert not tiny_actor.training and all(not p.requires_grad for p in tiny_actor.parameters())
    assert calls and all(not call["training"] and not call["grad_enabled"] for call in calls)
    assert all(torch.equal(before[name], parameter.detach()) for name, parameter in tiny_actor.named_parameters())


def test_reference_nll_never_silently_truncates_over_context_output(tiny_actor, tokenizer, monkeypatch):
    calls = capture_lm_calls(monkeypatch, tiny_actor)
    nll = ReferenceNLL(tiny_actor, tokenizer, device="cpu")
    output = " ".join(["alpha"] * 299 + ["beta"])
    try:
        scores = nll([output])
    except ValueError:
        return
    assert len(scores) == 1 and torch.isfinite(torch.tensor(scores[0]))
    observed = []
    for call in calls:
        for row, mask in zip(call["input_ids"], call["attention_mask"], strict=True):
            observed.extend(int(token) for token, active in zip(row, mask, strict=True)
                            if active and int(token) not in tokenizer.all_special_ids)
    assert len(observed) >= 300
    assert tokenizer.convert_tokens_to_ids("beta") in observed


@pytest.mark.integration
def test_cli_pinned_actor_origin_survives_missing_commit_hash_and_checkpoint_continuation(
    tiny_actor, tokenizer, sample_factory, train_config, tmp_path, monkeypatch,
):
    from cli.main import main

    expected_origin = f"{MODEL_ID}@{REVISION}"
    tiny_actor.config._commit_hash = None
    tiny_actor.config._name_or_path = MODEL_ID
    original_model_loader = AutoModelForCausalLM.from_pretrained
    original_tokenizer_loader = AutoTokenizer.from_pretrained

    def load_model(model_id, *args, **kwargs):
        if str(model_id) == MODEL_ID:
            assert kwargs["revision"] == REVISION
            return tiny_actor
        return original_model_loader(model_id, *args, **kwargs)

    def load_tokenizer(model_id, *args, **kwargs):
        if str(model_id) == MODEL_ID:
            assert kwargs["revision"] == REVISION
            return tokenizer
        return original_tokenizer_loader(model_id, *args, **kwargs)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    sample = sample_factory()
    sample["provenance"]["fixture"] = False
    data_path = tmp_path / "source.jsonl"
    data_path.write_text(json.dumps(sample) + "\n", encoding="utf-8")
    config = dict(train_config, mode="train", model={"id": MODEL_ID, "revision": REVISION})
    config_path = tmp_path / "pinned.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    first_output = tmp_path / "first-stage"
    assert main(["train-sft", "--config", str(config_path), "--data", str(data_path),
                 "--output", str(first_output)]) == 0
    first_report = json.loads((first_output / "training_report.json").read_text(encoding="utf-8"))
    assert first_report["model_origin"] == expected_origin
    assert first_report["parameters_changed"] and first_report["reloaded"]
    checkpoint = first_report["checkpoint_dir"]
    reloaded = original_model_loader(checkpoint, local_files_only=True)
    assert reloaded.config.gadsby_model_origin == expected_origin

    # An explicit prior checkpoint owns its origin, even if the config names another base model.
    config["model"] = {"id": "local-tests/other-model", "revision": "f" * 40}
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    continued_output = tmp_path / "continued-stage"
    assert main(["train-sft", "--config", str(config_path), "--data", str(data_path),
                 "--checkpoint", checkpoint, "--output", str(continued_output)]) == 0
    continued_report = json.loads((continued_output / "training_report.json").read_text(encoding="utf-8"))
    assert continued_report["model_origin"] == expected_origin
    assert continued_report["parameters_changed"] and continued_report["reloaded"]


@pytest.mark.integration
def test_bf16_sft_update_preserves_checkpoint_dtype_and_reloads(
    tiny_actor, tokenizer, actor_record, train_config, tmp_path,
):
    from actor.train import train_sft

    tiny_actor.to(dtype=torch.bfloat16)
    before = {name: parameter.detach().clone() for name, parameter in tiny_actor.named_parameters()}
    train_config["bf16"] = True
    report = train_sft(tiny_actor, tokenizer, [actor_record], train_config, tmp_path / "bf16-sft")
    assert report["steps"] == 1
    assert report["finite_gradients"] and report["parameters_changed"] and report["reloaded"]
    assert torch.isfinite(torch.tensor(report["initial_loss"]))
    assert torch.isfinite(torch.tensor(report["final_loss"]))
    assert any(not torch.equal(before[name], parameter.detach())
               for name, parameter in tiny_actor.named_parameters())
    assert all(torch.isfinite(parameter).all() for parameter in tiny_actor.parameters())
    loaded = AutoModelForCausalLM.from_pretrained(report["checkpoint_dir"], local_files_only=True, dtype="auto")
    assert {parameter.dtype for parameter in loaded.parameters()} == {torch.bfloat16}
    expected_state = tiny_actor.state_dict()
    actual_state = loaded.state_dict()
    assert expected_state.keys() == actual_state.keys()
    for name, expected in expected_state.items():
        assert actual_state[name].dtype == expected.dtype
        torch.testing.assert_close(actual_state[name], expected.cpu(), rtol=0, atol=0)
    tiny_actor.eval()
    loaded.eval()
    inputs = tokenizer("alpha beta gamma", return_tensors="pt")
    inputs.pop("token_type_ids", None)
    with torch.inference_mode():
        expected_logits = tiny_actor(**inputs).logits
        actual_logits = loaded(**inputs).logits
    assert actual_logits.dtype == expected_logits.dtype == torch.bfloat16
    torch.testing.assert_close(actual_logits.float(), expected_logits.float(), rtol=0, atol=0)


@pytest.mark.parametrize("origin", ["random", f"{MODEL_ID}@main", f"{MODEL_ID}@abc123", f"@{REVISION}"])
def test_named_pretrained_actor_requires_truthful_pinned_origin(
    tiny_actor, tokenizer, actor_record, train_config, tmp_path, origin,
):
    from actor.train import train_sft

    tiny_actor.config._name_or_path = MODEL_ID
    tiny_actor.config._commit_hash = None
    actor_record["provenance"]["fixture"] = False
    train_config.update(mode="train", model_origin=origin)
    with pytest.raises(ValueError):
        train_sft(tiny_actor, tokenizer, [actor_record], train_config, tmp_path / "invalid-origin")
