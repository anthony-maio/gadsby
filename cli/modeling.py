"""Model construction and frozen scoring callbacks used by commands."""

import re
from pathlib import Path

import torch


def make_tiny_models(samples, *, seed=17, max_length=256):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import (
        BertConfig,
        BertModel,
        GPT2Config,
        GPT2LMHeadModel,
        PreTrainedTokenizerFast,
    )

    from critic.model import GadsbyCritic

    torch.manual_seed(seed)
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[BOS]", "[EOS]"]
    splitter = pre_tokenizers.Whitespace()
    corpus = [s["text"] for s in samples] + [s["reference_text"] or "" for s in samples]
    corpus.append("Rewrite this text while preserving all facts: clean source output")
    words = sorted({word for text in corpus for word, _ in splitter.pre_tokenize_str(text)} - set(special))
    raw = Tokenizer(models.WordLevel({word: i for i, word in enumerate(special + words)},
                                     unk_token="[UNK]"))
    raw.pre_tokenizer = splitter
    raw.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
        sep_token="[SEP]", bos_token="[BOS]", eos_token="[EOS]", model_max_length=max_length)
    backbone = BertModel(BertConfig(
        vocab_size=len(tokenizer), hidden_size=24, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=max_length, hidden_dropout_prob=0,
        attention_probs_dropout_prob=0, pad_token_id=tokenizer.pad_token_id))
    actor = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(tokenizer), n_embd=24, n_layer=1, n_head=2, n_positions=max_length,
        n_ctx=max_length, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id))
    actor.model_origin = "random"
    return GadsbyCritic(backbone, 24), actor, tokenizer


def require_pinned(model_id, revision):
    if not Path(model_id).is_dir() and not re.fullmatch(r"[0-9a-fA-F]{40}", revision or ""):
        raise ValueError("Remote model loading requires an immutable 40-character commit revision")


class CriticCallback:
    def __init__(self, model, tokenizer, *, window_size=128, stride=64, repeat2=False,
                 device="cpu"):
        self.model = model.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.options = {"window_size": window_size, "stride": stride,
                        "repeat2": repeat2, "device": device}

    def __call__(self, texts):
        from critic.inference import predict_text

        return [predict_text(self.model, self.tokenizer, text, **self.options) for text in texts]


class ReferenceNLL:
    """Mean next-token loss over completion tokens, excluding padding and special IDs."""

    def __init__(self, model, tokenizer, *, device="cpu"):
        self.model = model.to(device).requires_grad_(False).eval()
        self.tokenizer, self.device = tokenizer, device

    def __call__(self, outputs):
        values = []
        limit = getattr(self.model.config, "max_position_embeddings", None)
        for text in outputs:
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            prefix = self.tokenizer.bos_token_id
            if prefix is None:
                prefix = self.tokenizer.eos_token_id
            if prefix is None:
                raise ValueError("Reference NLL needs a BOS or EOS prefix token")
            if not ids or (limit is not None and len(ids) + 1 > limit):
                raise ValueError("Reference NLL completion is empty or exceeds the context limit")
            tensor = torch.tensor([[prefix] + ids], device=self.device)
            with torch.inference_mode():
                logits = self.model(input_ids=tensor, attention_mask=torch.ones_like(tensor)).logits
                losses = torch.nn.functional.cross_entropy(
                    logits[0, :-1].float(), tensor[0, 1:], reduction="none")
                valid = torch.tensor([token not in self.tokenizer.all_special_ids for token in ids],
                                     device=self.device)
                if not valid.any():
                    raise ValueError("Reference NLL has no valid completion tokens")
                values.append(float(losses[valid].mean()))
        return values


class ChunkedFidelity:
    """Conservative minimum cosine over aligned, bounded semantic-model chunks."""

    def __init__(self, model_id, revision, *, device="cpu", max_length=256,
                 local_files_only=False, pooling="cls"):
        from transformers import AutoModel, AutoTokenizer

        require_pinned(model_id, revision)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, local_files_only=local_files_only,
            trust_remote_code=False, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("Fidelity chunking requires a fast tokenizer")
        self.model = AutoModel.from_pretrained(
            model_id, revision=revision, local_files_only=local_files_only,
            trust_remote_code=False).to(device).requires_grad_(False).eval()
        limit = getattr(self.model.config, "max_position_embeddings", max_length)
        self.max_length, self.device = min(max_length, limit), device
        if pooling not in {"cls", "mean"}:
            raise ValueError("Fidelity pooling must be cls or mean")
        self.pooling = pooling

    def _chunks(self, text):
        encoding = self.tokenizer(text, add_special_tokens=False).encodings[0]
        capacity = self.max_length - self.tokenizer.num_special_tokens_to_add(False)
        if capacity < 1 or not encoding.ids:
            raise ValueError("Fidelity needs nonempty text and positive chunk capacity")
        result = []
        encoding.truncate(capacity, stride=0)
        for chunk in [encoding, *encoding.overflowing]:
            processed = self.tokenizer.backend_tokenizer.post_process(chunk, add_special_tokens=True)
            prepared = {"input_ids": torch.tensor([processed.ids], device=self.device),
                        "attention_mask": torch.tensor([processed.attention_mask], device=self.device)}
            with torch.inference_mode():
                hidden = self.model(**prepared).last_hidden_state.float()
                if self.pooling == "cls":
                    pooled = hidden[:, 0][0]
                else:
                    mask = prepared["attention_mask"].unsqueeze(-1)
                    pooled = (hidden * mask).sum(1)[0] / mask.sum(1)[0]
                result.append(torch.nn.functional.normalize(pooled, p=2, dim=0))
        return result

    def __call__(self, sources, outputs):
        results = []
        for source, output in zip(sources, outputs, strict=True):
            left, right = self._chunks(source), self._chunks(output)
            if len(left) != len(right):
                results.append(0.0)
                continue
            results.append(min(float(torch.nn.functional.cosine_similarity(a, b, dim=0).clamp(0, 1))
                               for a, b in zip(left, right, strict=True)))
        return results
