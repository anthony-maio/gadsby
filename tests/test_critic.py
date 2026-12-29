import math
from types import SimpleNamespace

import pytest
import torch

from critic.inference import predict_text
from critic.model import GadsbyCritic, critic_loss
from critic.train import load_critic, train_critic
from critic.windows import collate_windows, make_windows, stitch_probabilities


def model_inputs(batch):
    return {name: batch[name] for name in (
        "input_ids", "attention_mask", "special_tokens_mask", "supervision_mask"
    )}


def test_four_head_shapes_and_isolated_probe_gradient(tiny_backbone, tokenizer, sample_factory):
    model = GadsbyCritic(tiny_backbone, hidden_size=16)
    windows = make_windows(sample_factory(), tokenizer, window_size=16, stride=8)
    batch = collate_windows(windows, tokenizer.pad_token_id)
    outputs = model(**model_inputs(batch))
    b, length = batch["input_ids"].shape
    assert {key: tuple(value.shape) for key, value in outputs.items()} == {
        "token_logits": (b, length, 3), "segment_logits": (b, 15),
        "mixed_logits": (b, 2), "humanizer_logits": (b, 4),
    }
    probe_loss = torch.nn.functional.cross_entropy(outputs["humanizer_logits"], torch.full((b,), 2))
    probe_loss.backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in tiny_backbone.parameters())
    backbone_ids = {id(p) for p in tiny_backbone.parameters()}
    head_gradients = [p.grad for p in model.parameters() if id(p) not in backbone_ids and p.grad is not None]
    assert head_gradients
    assert all(torch.isfinite(g).all() for g in head_gradients)
    assert any(torch.count_nonzero(g) > 0 for g in head_gradients)


class ContextFreeBackbone(torch.nn.Module):
    """Known token vectors make the public pooling behavior observable."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(12, 4)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(48, dtype=torch.float32).reshape(12, 4) / 10)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


@pytest.mark.parametrize("pooling", ["mean", "last"])
@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_pooling_excludes_padding_specials_and_unsupervised_positions(pooling, padding_side):
    model = GadsbyCritic(ContextFreeBackbone(), hidden_size=4, pooling=pooling).eval()
    clean_ids = torch.tensor([[2, 4]])
    clean = model(clean_ids, torch.ones_like(clean_ids), torch.zeros_like(clean_ids),
                  torch.ones_like(clean_ids, dtype=torch.bool))
    ids = [9, 2, 4, 8, 7]
    attention = [1, 1, 1, 1, 1]
    specials = [1, 0, 0, 1, 0]
    supervision = [False, True, True, False, False]
    if padding_side == "left":
        ids = [11, 11] + ids
        attention = [0, 0] + attention
        specials = [1, 1] + specials
        supervision = [False, False] + supervision
    else:
        ids += [11, 11]
        attention += [0, 0]
        specials += [1, 1]
        supervision += [False, False]
    padded = model(torch.tensor([ids]), torch.tensor([attention]), torch.tensor([specials]),
                   torch.tensor([supervision]))
    for key in ("segment_logits", "mixed_logits", "humanizer_logits"):
        torch.testing.assert_close(padded[key], clean[key])
    if pooling == "last":
        last = model(torch.tensor([[4]]), torch.ones((1, 1), dtype=torch.long))
        for key in ("segment_logits", "mixed_logits", "humanizer_logits"):
            torch.testing.assert_close(clean[key], last[key])


@pytest.mark.parametrize("pooling", ["mean", "last"])
def test_no_valid_pooling_position_is_rejected(pooling):
    model = GadsbyCritic(ContextFreeBackbone(), hidden_size=4, pooling=pooling)
    with pytest.raises(ValueError):
        model(torch.tensor([[1, 2]]), torch.ones((1, 2), dtype=torch.long),
              supervision_mask=torch.zeros((1, 2), dtype=torch.bool))


def test_fully_ignored_heads_have_finite_differentiable_zero_loss():
    outputs = {name: torch.randn(shape, requires_grad=True) for name, shape in {
        "token_logits": (2, 5, 3), "segment_logits": (2, 15),
        "mixed_logits": (2, 2), "humanizer_logits": (2, 4),
    }.items()}
    losses = critic_loss(outputs, torch.full((2, 5), -100), *[torch.full((2,), -100) for _ in range(3)])
    assert set(losses) == {"total", "token", "segment", "mixed", "humanizer"}
    for loss in losses.values():
        assert loss.ndim == 0 and loss.requires_grad and torch.isfinite(loss) and loss.item() == 0
    losses["total"].backward()
    for logits in outputs.values():
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all() and torch.count_nonzero(logits.grad) == 0


@pytest.mark.parametrize("weight", [-1, math.nan, math.inf])
def test_invalid_loss_weights_are_rejected(weight):
    outputs = {name: torch.randn(shape, requires_grad=True) for name, shape in {
        "token_logits": (1, 2, 3), "segment_logits": (1, 15),
        "mixed_logits": (1, 2), "humanizer_logits": (1, 4),
    }.items()}
    with pytest.raises(ValueError):
        critic_loss(outputs, torch.zeros((1, 2), dtype=torch.long),
                    *[torch.zeros(1, dtype=torch.long) for _ in range(3)], weights={"token": weight})


@pytest.mark.parametrize("repeat2", [False, True])
def test_unicode_overlap_stitching_matches_character_observation_average(tokenizer, sample_factory, repeat2):
    text = "alpha caf\u00e9 \U0001f642 beta gamma delta na\u00efve epsilon zeta"
    windows = make_windows(sample_factory(text=text), tokenizer, window_size=6, stride=2, repeat2=repeat2)
    assert len(windows) > 1
    probabilities = []
    expected = torch.zeros((len(text), 3))
    counts = torch.zeros(len(text))
    for index, window in enumerate(windows):
        p = torch.tensor([0.1 + index * 0.02, 0.3, 0.6 - index * 0.02])
        probabilities.append(p.repeat(len(window.input_ids), 1))
        for (start, end), selected in zip(window.offsets, window.supervision_mask, strict=True):
            if selected and end > start:
                expected[start:end] += p
                counts[start:end] += 1
    covered = counts > 0
    expected[covered] /= counts[covered, None]
    actual, actual_counts = stitch_probabilities(windows, probabilities, len(text))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_counts.to(torch.float32), counts)
    assert all(actual_counts[i] > 0 for i, char in enumerate(text) if not char.isspace())
    torch.testing.assert_close(actual[covered].sum(-1), torch.ones(int(covered.sum())))
    assert torch.count_nonzero(actual[~covered]) == 0
    assert any(counts > 1)


def test_repeat2_preserves_original_offsets_and_only_supervises_second_copy(tokenizer, sample_factory):
    ordinary = make_windows(sample_factory(text="alpha caf\u00e9 beta gamma"), tokenizer,
                            window_size=6, stride=2)
    repeated = make_windows(sample_factory(text="alpha caf\u00e9 beta gamma"), tokenizer,
                            window_size=6, stride=2, repeat2=True)
    assert len(repeated) == len(ordinary)
    for single, double in zip(ordinary, repeated, strict=True):
        size = len(single.input_ids)
        assert double.input_ids == single.input_ids * 2
        assert double.offsets == single.offsets * 2
        assert double.token_labels[:size] == [-100] * size
        assert not any(double.supervision_mask[:size])
        assert double.supervision_mask[size:] == single.supervision_mask
        assert double.token_labels[size:] == single.token_labels
        for name in ("segment_label", "mixed_label", "humanizer_label"):
            assert getattr(double, name) == getattr(single, name)


@pytest.mark.parametrize("repeat2", [False, True])
def test_scalar_targets_belong_to_the_window_not_the_whole_document(tokenizer, sample_factory, repeat2):
    sample = sample_factory(text="alpha beta gamma delta", spans=[
        {"start": 0, "end": 10, "label": "human", "confidence": 1.0, "method": "known"},
        {"start": 11, "end": 22, "label": "generated", "confidence": 1.0, "method": "known"},
    ])
    windows = make_windows(sample, tokenizer, window_size=4, stride=2, repeat2=repeat2)
    assert len(windows) == 2
    assert [w.segment_label for w in windows] == [0, 14]
    assert [w.mixed_label for w in windows] == [0, 0]
    assert [w.humanizer_label for w in windows] == [0, 1]


@pytest.mark.parametrize("repeat2", [False, True])
def test_low_confidence_is_ignored_but_remains_poolable(tokenizer, sample_factory, repeat2):
    windows = make_windows(sample_factory(text="alpha beta", label="generated", confidence=0.49),
                           tokenizer, window_size=8, stride=4, repeat2=repeat2)
    assert windows
    for window in windows:
        assert all(label == -100 for label in window.token_labels)
        assert any(window.supervision_mask)
        assert (window.segment_label, window.mixed_label, window.humanizer_label) == (-100, -100, -100)


def test_exact_confidence_threshold_is_supervised_and_cross_class_token_is_masked(tokenizer, sample_factory):
    sample = sample_factory(text="alpha beta", spans=[
        {"start": 0, "end": 2, "label": "human", "confidence": 1.0, "method": "known"},
        {"start": 2, "end": 5, "label": "generated", "confidence": 1.0, "method": "known"},
        {"start": 6, "end": 10, "label": "human", "confidence": 0.5, "method": "known"},
    ])
    window = make_windows(sample, tokenizer, window_size=8, stride=4)[0]
    labels = {offset: label for offset, label in zip(window.offsets, window.token_labels, strict=True)}
    assert labels[(0, 5)] == -100
    assert labels[(6, 10)] == 0
    assert labels[(0, 0)] == -100


@pytest.mark.parametrize("side", ["left", "right"])
def test_collation_padding_is_masked_and_preserves_scalar_labels(tokenizer, sample_factory, side):
    windows = [make_windows(sample_factory(text=text), tokenizer, window_size=8, stride=4)[0]
               for text in ("alpha", "alpha beta gamma")]
    batch = collate_windows(windows, tokenizer.pad_token_id, padding_side=side)
    assert set(batch) == {
        "input_ids", "attention_mask", "special_tokens_mask", "supervision_mask", "token_labels",
        "segment_labels", "mixed_labels", "humanizer_labels",
    }
    padding = batch["attention_mask"] == 0
    assert padding.any()
    assert (batch["input_ids"][padding] == tokenizer.pad_token_id).all()
    assert (batch["token_labels"][padding] == -100).all()
    assert not batch["supervision_mask"][padding].any()
    assert batch["segment_labels"].tolist() == [w.segment_label for w in windows]
    assert batch["mixed_labels"].tolist() == [w.mixed_label for w in windows]
    assert batch["humanizer_labels"].tolist() == [w.humanizer_label for w in windows]
    edge = 0 if side == "left" else -1
    assert batch["attention_mask"][0, edge] == 0


@pytest.mark.parametrize("stride", [0, -1, 7])
def test_invalid_window_stride_rejected(tokenizer, sample_factory, stride):
    with pytest.raises(ValueError):
        make_windows(sample_factory(), tokenizer, window_size=6, stride=stride)


@pytest.mark.parametrize("change", [
    lambda s: s.update(split="test"),
    lambda s: s["provenance"].update(lane="research"),
    lambda s: s["provenance"].update(benchmark_only=True),
    lambda s: s["provenance"].update(training_allowed=False),
    lambda s: s["provenance"].update(source_license="All Rights Reserved"),
    lambda s: s["provenance"].pop("source_license"),
])
def test_critic_trainer_validates_admission_before_training(sample_factory, train_config, tmp_path, change):
    sample = sample_factory()
    change(sample)
    with pytest.raises(ValueError, match=sample["id"]):
        train_critic(None, None, [sample], train_config, tmp_path)


def test_critic_trainer_rejects_fixture_without_smoke_mode(sample_factory, train_config, tmp_path):
    train_config.pop("mode")
    sample = sample_factory()
    with pytest.raises(ValueError, match=sample["id"]):
        train_critic(None, None, [sample], train_config, tmp_path)


@pytest.mark.integration
def test_critic_updates_saves_and_reloads_predictions(tiny_backbone, tokenizer, sample_factory, train_config, tmp_path):
    sample = sample_factory(text="alpha beta gamma delta")
    model = GadsbyCritic(tiny_backbone, hidden_size=16)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    report = train_critic(model, tokenizer, [sample], train_config, tmp_path / "critic")
    assert report["steps"] >= 1
    assert all(math.isfinite(report[key]) for key in ("initial_loss", "final_loss"))
    assert report["finite_gradients"] and report["parameters_changed"] and report["reloaded"]
    assert any(not torch.equal(before[name], p.detach()) for name, p in model.named_parameters())
    assert report["seed"] == 17 and report["data_ids"] == [sample["id"]]
    assert report["model_origin"] == "random"
    reloaded, loaded_tokenizer, metadata = load_critic(report["checkpoint_dir"])
    assert isinstance(metadata, dict)
    text = sample["text"]
    model.eval()
    reloaded.eval()
    expected = predict_text(model, tokenizer, text, window_size=8, stride=4)
    actual = predict_text(reloaded, loaded_tokenizer, text, window_size=8, stride=4)
    assert actual["score_definition"] == "expected_ai_fraction_v1"
    assert actual["window_ai_fractions"] == pytest.approx(expected["window_ai_fractions"], abs=1e-6)
    assert actual["humanizer_probability"] == pytest.approx(expected["humanizer_probability"], abs=1e-6)
    assert actual["max_window_ai_fraction"] == pytest.approx(max(actual["window_ai_fractions"]))
    assert actual["text"] == text and actual["spans"]
    assert 0 <= actual["humanizer_probability"] <= 1
    covered = set()
    for span in actual["spans"]:
        covered.update(range(span["start"], span["end"]))
    assert all(i in covered for i, char in enumerate(text) if not char.isspace())
    with pytest.raises(ValueError):
        predict_text(reloaded, loaded_tokenizer, "")


def test_finite_large_fp16_logits_keep_ignored_losses_and_gradients_finite():
    outputs = {name: torch.full(shape, 65504, dtype=torch.float16, requires_grad=True)
               for name, shape in {
                   "token_logits": (2, 5, 3), "segment_logits": (2, 15),
                   "mixed_logits": (2, 2), "humanizer_logits": (2, 4),
               }.items()}
    assert all(torch.isfinite(logits).all() for logits in outputs.values())
    losses = critic_loss(outputs, torch.full((2, 5), -100), *[torch.full((2,), -100) for _ in range(3)])
    for loss in losses.values():
        assert torch.isfinite(loss) and loss.item() == 0 and loss.requires_grad
    losses["total"].backward()
    for logits in outputs.values():
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all() and torch.count_nonzero(logits.grad) == 0


@pytest.mark.integration
def test_critic_step_uses_active_supervision_instead_of_only_weight_decay(
    tiny_backbone, tokenizer, sample_factory, train_config, tmp_path,
):
    known = sample_factory(text="alpha beta")
    unknown = sample_factory(text="gamma delta", id="unknown", source_id="unknown-source",
                             group_id="unknown-group", label="unknown")
    model = GadsbyCritic(tiny_backbone, hidden_size=16)
    train_config["weight_decay"] = 0.1
    report = train_critic(model, tokenizer, [known, unknown], train_config, tmp_path / "active-objective")
    assert report["steps"] == 1
    assert report["parameters_changed"] and report["finite_gradients"] and report["reloaded"]
    assert math.isfinite(report["initial_loss"]) and report["initial_loss"] > 0
    assert math.isfinite(report["final_loss"]) and report["final_loss"] > 0


def test_critic_cannot_report_success_with_no_active_training_objective(
    tiny_backbone, tokenizer, sample_factory, train_config, tmp_path,
):
    unknown = sample_factory(text="gamma delta", label="unknown")
    model = GadsbyCritic(tiny_backbone, hidden_size=16)
    train_config["weight_decay"] = 0.1
    with pytest.raises(ValueError):
        train_critic(model, tokenizer, [unknown], train_config, tmp_path / "no-objective")
