import copy
import hashlib
import os

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    BertConfig,
    BertModel,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)


os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
torch.set_num_threads(1)


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: runs real local training or CLI orchestration")


@pytest.fixture
def sample_factory():
    def make(text="Alice keeps twelve green books in the small library near town.",
             label="human", confidence=1.0, **overrides):
        sample = {
            "schema_version": 1,
            "id": "sample-1",
            "source_id": "source-1",
            "group_id": "group-1",
            "split": "train",
            "text": text,
            "reference_text": text,
            "spans": [{"start": 0, "end": len(text), "label": label,
                       "confidence": confidence, "method": "controlled-fixture"}],
            "provenance": {
                "source_uri": "fixture://source-1",
                "source_license": "CC0-1.0",
                "source_terms": [],
                "owner_permission": None,
                "training_allowed": True,
                "benchmark_only": False,
                "lane": "baseline",
                "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "crawl_timestamp": None,
                "crawl_id": None,
                "generator_family": None,
                "transformation_family": "identity",
                "synthetic": False,
                "fixture": True,
                "humanizer_applied": False,
            },
            "required_facts": ["Alice", "twelve"],
        }
        sample.update(copy.deepcopy(overrides))
        return sample
    return make


@pytest.fixture
def tokenizer():
    words = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[BOS]", "[EOS]",
        "Alice", "keeps", "twelve", "green", "books", "in", "the", "small",
        "library", "near", "town", ".", "alpha", "beta", "gamma", "delta",
        "epsilon", "zeta", "eta", "theta", "caf\u00e9", "\U0001f642", "na\u00efve",
        "Rewrite", "this", "text", "while", "preserving", "all", "facts", ":",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "and", "a", "is", "of", "to", "clean", "source", "output",
    ]
    raw = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]",
        cls_token="[CLS]", sep_token="[SEP]", bos_token="[BOS]", eos_token="[EOS]",
        model_max_length=256,
    )


@pytest.fixture
def tiny_backbone(tokenizer):
    torch.manual_seed(17)
    return BertModel(BertConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=24, max_position_embeddings=256,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        pad_token_id=tokenizer.pad_token_id,
    ))


@pytest.fixture
def tiny_actor(tokenizer):
    torch.manual_seed(17)
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=len(tokenizer), n_embd=16, n_layer=1, n_head=2,
        n_positions=256, n_ctx=256, resid_pdrop=0.0, embd_pdrop=0.0,
        attn_pdrop=0.0, bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    ))


@pytest.fixture
def train_config():
    return {
        "max_steps": 1, "learning_rate": 0.01, "max_length": 128,
        "seed": 17, "device": "cpu", "lane": "baseline", "mode": "smoke",
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1,
    }


@pytest.fixture
def actor_record(sample_factory):
    sample = sample_factory()
    return {
        key: copy.deepcopy(sample[key])
        for key in ("id", "source_id", "group_id", "split", "required_facts", "provenance")
    } | {
        "prompt": "Rewrite this text while preserving all facts: " + sample["text"],
        "source": sample["text"], "lane": "baseline", "target": sample["text"],
        "chosen": sample["text"], "rejected": sample["text"] + " " + sample["text"],
        "preference_method": "controlled-meaning-preserving-repetition",
    }
