"""Shared representation and four independent provenance objectives."""

import math
import re
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class GadsbyCritic(nn.Module):
    """A token classifier, fraction classifier, mixture head, and detached probe."""

    def __init__(self, backbone, hidden_size: int, pooling: str = "mean"):
        super().__init__()
        if pooling not in {"mean", "last"}:
            raise ValueError("pooling must be 'mean' or 'last'")
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.pooling = pooling
        parameter = next(backbone.parameters(), None)
        factory = ({"device": parameter.device, "dtype": parameter.dtype}
                   if parameter is not None and parameter.is_floating_point() else {})
        self.token_head = nn.Linear(hidden_size, 3, **factory)
        self.segment_head = nn.Linear(hidden_size, 15, **factory)
        self.mixed_head = nn.Linear(hidden_size, 2, **factory)
        self.humanizer_head = nn.Linear(hidden_size, 4, **factory)
        config = getattr(backbone, "config", None)
        source = getattr(config, "_name_or_path", "")
        revision = getattr(config, "_commit_hash", None)
        self.model_reference = source or None
        self.model_revision = revision
        self.model_origin = (f"{source}@{revision}" if source and revision
                             else f"local:{source}" if source else "random")

    @classmethod
    def from_pretrained(cls, model_name_or_path, *, revision=None, pooling="mean",
                        local_files_only=False, **backbone_kwargs):
        """Load a standard encoder or decoder backbone without remote Python code.

        Remote references must identify an immutable commit. Local saved models
        are also supported; their source path is retained in checkpoint metadata.
        """
        from transformers import AutoModel

        is_local = Path(model_name_or_path).is_dir()
        if not is_local and not (isinstance(revision, str)
                                 and re.fullmatch(r"[0-9a-fA-F]{40}", revision)):
            raise ValueError("A remote pretrained backbone requires a pinned commit revision")
        if backbone_kwargs.pop("trust_remote_code", False):
            raise ValueError("Remote model code is not permitted")
        backbone = AutoModel.from_pretrained(
            model_name_or_path, revision=revision, local_files_only=local_files_only,
            trust_remote_code=False, **backbone_kwargs,
        )
        size = getattr(backbone.config, "hidden_size", None)
        if size is None:
            size = getattr(backbone.config, "n_embd", None)
        model = cls(backbone, size, pooling=pooling)
        model.model_reference = str(model_name_or_path)
        model.model_revision = revision or getattr(backbone.config, "_commit_hash", None)
        model.model_origin = (f"{model.model_reference}@{model.model_revision}"
                              if model.model_revision else f"local:{model.model_reference}")
        return model

    def forward(self, input_ids, attention_mask, special_tokens_mask=None,
                supervision_mask=None):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("input_ids and attention_mask must have the same [batch, length] shape")
        valid = attention_mask.bool()
        if special_tokens_mask is not None:
            if special_tokens_mask.shape != input_ids.shape:
                raise ValueError("special_tokens_mask shape does not match input_ids")
            valid = valid & ~special_tokens_mask.bool()
        if supervision_mask is not None:
            if supervision_mask.shape != input_ids.shape:
                raise ValueError("supervision_mask shape does not match input_ids")
            valid = valid & supervision_mask.bool()
        if not valid.any(dim=1).all():
            raise ValueError("Every row needs at least one valid content position for pooling")
        max_positions = getattr(getattr(self.backbone, "config", None),
                                "max_position_embeddings", None)
        if max_positions is not None and input_ids.shape[1] > max_positions:
            raise ValueError("Encoded window exceeds the backbone position limit")
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "mean":
            masked = hidden.masked_fill(~valid.unsqueeze(-1), 0)
            pooled = masked.sum(dim=1) / valid.sum(dim=1, keepdim=True).to(hidden.dtype)
        else:
            positions = torch.arange(hidden.shape[1], device=hidden.device).expand_as(valid)
            last = positions.masked_fill(~valid, -1).amax(dim=1)
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
        return {
            "token_logits": self.token_head(hidden),
            "segment_logits": self.segment_head(pooled),
            "mixed_logits": self.mixed_head(pooled),
            "humanizer_logits": self.humanizer_head(pooled.detach()),
        }


def critic_loss(outputs: Mapping[str, torch.Tensor], token_labels, segment_labels,
                mixed_labels, humanizer_labels, weights: Mapping[str, float] | None = None):
    """Compute masked cross entropies, including differentiable empty objectives."""
    head_weights = dict.fromkeys(("token", "segment", "mixed", "humanizer"), 1.0)
    if weights is not None:
        if set(weights) - set(head_weights):
            raise ValueError("Unrecognized critic loss weight")
        head_weights.update(weights)
    for name, value in head_weights.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} loss weight must be finite and nonnegative")
    labels = {"token": token_labels, "segment": segment_labels,
              "mixed": mixed_labels, "humanizer": humanizer_labels}
    losses = {}
    for name, target in labels.items():
        logits = outputs[f"{name}_logits"]
        flat_logits, flat_target = logits.reshape(-1, logits.shape[-1]), target.reshape(-1)
        valid = flat_target != -100
        # An empty sum retains the gradient connection without overflowing on
        # large finite half-precision logits in a fully ignored objective.
        losses[name] = (F.cross_entropy(flat_logits[valid], flat_target[valid])
                        if valid.any() else flat_logits[:0].sum())
    losses["total"] = sum(losses[name] * head_weights[name] for name in labels)
    return losses
