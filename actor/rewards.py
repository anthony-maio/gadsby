"""Sequence rewards with strict failure guards and separately logged components."""

from __future__ import annotations

import inspect
import math
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Real

import torch

from .data import facts_present


@dataclass
class RewardConfig:
    min_length_ratio: float = 0.6
    max_length_ratio: float = 1.8
    min_fidelity: float = 0.88
    repetition_limit: float = 0.5
    style_weight: float = 1.0
    humanizer_weight: float = 0.25
    nll_weight: float = 0.05
    max_mean_nll: float = 5.0
    failure_reward: float = -2.0


def _finite(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _fraction(value) -> bool:
    return _finite(value) and 0 <= value <= 1


def _bad_text(text) -> bool:
    return (
        not isinstance(text, str)
        or not text.strip()
        or any(
            c == "\ufffd"
            or unicodedata.category(c) in ("Cs", "Cf")
            or (unicodedata.category(c) == "Cc" and c not in "\t\n\r")
            for c in text
        )
    )


def _repetition(text: str) -> float:
    words = text.casefold().split()
    triples = list(zip(words, words[1:], words[2:]))
    return sum(count - 1 for count in Counter(triples).values()) / len(triples) if triples else 0.0


class RewriteReward:
    def __init__(self, critic_fn, fidelity_fn, nll_fn, config: RewardConfig | None = None):
        self.config = config or RewardConfig()
        for key, value in asdict(self.config).items():
            if not _finite(value):
                raise ValueError(f"reward {key} must be finite")
        if self.config.failure_reward >= -1:
            raise ValueError("failure_reward must be strictly below -1")
        for key in (
            "style_weight",
            "humanizer_weight",
            "nll_weight",
            "max_mean_nll",
            "min_length_ratio",
            "max_length_ratio",
        ):
            if getattr(self.config, key) < 0:
                raise ValueError(f"reward {key} must be nonnegative")
        if self.config.max_length_ratio < self.config.min_length_ratio:
            raise ValueError("max_length_ratio must be at least min_length_ratio")
        for key in ("min_fidelity", "repetition_limit"):
            if not _fraction(getattr(self.config, key)):
                raise ValueError(f"reward {key} must be in [0, 1]")
        self.critic_fn, self.fidelity_fn, self.nll_fn = critic_fn, fidelity_fn, nll_fn
        self.models = []
        for callback in (critic_fn, fidelity_fn, nll_fn):
            if not callable(callback):
                raise TypeError("reward callbacks must be callable")
            candidates = [
                callback,
                getattr(callback, "__self__", None),
                getattr(callback, "model", None),
            ]
            # Plain functions may close over frozen reward models. Inspect only
            # their referenced values, never arbitrary application object graphs.
            if inspect.isfunction(callback):
                closure = inspect.getclosurevars(callback)
                candidates.extend(closure.nonlocals.values())
                candidates.extend(closure.globals.values())
            for candidate in candidates:
                if isinstance(candidate, torch.nn.Module) and all(
                    candidate is not existing for existing in self.models
                ):
                    candidate.requires_grad_(False).eval()
                    self.models.append(candidate)

    def score(
        self,
        sources: Sequence[str],
        completions: Sequence[str],
        required_facts: Sequence[Sequence[str]] | None = None,
    ) -> list[dict]:
        if len(sources) != len(completions):
            raise ValueError("sources and completions must have equal lengths")
        facts = [[] for _ in sources] if required_facts is None else required_facts
        if len(facts) != len(sources):
            raise ValueError("required_facts must align with sources")
        if any(_bad_text(source) for source in sources):
            raise ValueError("sources must contain valid nonempty text")
        for row in facts:
            if not isinstance(row, (list, tuple)) or any(
                not isinstance(fact, str) or not fact.strip() for fact in row
            ):
                raise ValueError("required_facts must contain lists of nonempty strings")
        results, eligible = [], []
        for index, (source, output, row_facts) in enumerate(
            zip(sources, completions, facts, strict=True)
        ):
            row = {
                "reward": float(self.config.failure_reward),
                "unclipped_reward": None,
                "style": None,
                "humanizer_probability": None,
                "fidelity": None,
                "mean_nll": None,
                "length_ratio": None,
                "repetition": None,
                "facts_ok": False,
                "hard_fail": True,
                "reasons": [],
            }
            results.append(row)
            if _bad_text(output):
                row["reasons"].append("empty or malformed output")
                continue
            row["length_ratio"] = len(output.split()) / len(source.split())
            row["repetition"] = _repetition(output)
            row["facts_ok"] = facts_present(output, row_facts)
            if (
                not self.config.min_length_ratio
                <= row["length_ratio"]
                <= self.config.max_length_ratio
            ):
                row["reasons"].append("length ratio outside limits")
            if row["repetition"] > self.config.repetition_limit:
                row["reasons"].append("repetition exceeds limit")
            if not row["facts_ok"]:
                row["reasons"].append("required facts missing")
            eligible.append(index)
        if not eligible:
            return results
        outputs = [completions[i] for i in eligible]
        aligned_sources = [sources[i] for i in eligible]
        for model in self.models:
            model.eval()
        with torch.inference_mode():
            critics = self.critic_fn(outputs)
            fidelities = self.fidelity_fn(aligned_sources, outputs)
            nlls = self.nll_fn(outputs)
        for name, values in (("critic", critics), ("fidelity", fidelities), ("nll", nlls)):
            if not isinstance(values, (list, tuple)) or len(values) != len(eligible):
                raise ValueError(f"{name} callback length does not match inputs")
        for index, critic, fidelity, nll in zip(eligible, critics, fidelities, nlls, strict=True):
            row = results[index]
            fractions = critic.get("window_ai_fractions") if isinstance(critic, Mapping) else None
            humanizer = critic.get("humanizer_probability") if isinstance(critic, Mapping) else None
            if (
                not isinstance(fractions, (list, tuple))
                or not fractions
                or not all(_fraction(value) for value in fractions)
            ):
                row["reasons"].append("invalid critic window fractions")
            else:
                row["style"] = float(1 - max(fractions))
            if not _fraction(humanizer):
                row["reasons"].append("invalid humanizer probability")
            else:
                row["humanizer_probability"] = float(humanizer)
            if not _fraction(fidelity):
                row["reasons"].append("invalid fidelity")
            else:
                row["fidelity"] = float(fidelity)
                if fidelity < self.config.min_fidelity:
                    row["reasons"].append("fidelity below threshold")
            if not _finite(nll) or nll < 0:
                row["reasons"].append("invalid mean NLL")
            else:
                row["mean_nll"] = float(nll)
            if row["reasons"]:
                continue
            value = (
                self.config.style_weight * row["style"]
                - self.config.humanizer_weight * humanizer
                - self.config.nll_weight * max(0, nll - self.config.max_mean_nll)
            )
            if not math.isfinite(value):
                row["reasons"].append("nonfinite reward formula")
                continue
            row.update(
                reward=float(min(1, max(-1, value))), unclipped_reward=float(value), hard_fail=False
            )
        return results
