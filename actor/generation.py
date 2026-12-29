"""Native local dependencies for saved, unscored editor generation."""

import gc
import json
import math
import os
import time


class NativeDependencies:
    def __init__(self):
        if os.name != "posix":
            raise ValueError("Native generation requires POSIX")

    def authenticate_base(self, path, *, expected_sha256):
        from actor.initialization import authenticate_base_artifacts
        return authenticate_base_artifacts(path, expected_sha256=expected_sha256)

    def load_tokenizer(self, root):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)

    def load_model(self, root):
        import torch
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            root, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa")
        model.to("cuda").eval().requires_grad_(False)
        return model

    def verify_base(self, model, tokenizer, *, base_context, config):
        from actor.initialization import verify_fresh_base_model
        return verify_fresh_base_model(model, tokenizer, base_context=base_context, config=config)

    def verify_candidate(self, model, *, base_context, training_report):
        import torch
        from transformers import AutoConfig, PreTrainedModel, PretrainedConfig
        from actor.initialization import _REMOVED

        def require(value):
            if not value:
                raise ValueError("Invalid native candidate")

        manifest = base_context["manifest"]
        qualified = lambda value: type(value).__module__ + "." + type(value).__name__
        require(isinstance(model, PreTrainedModel) and qualified(model) == manifest["base"]["model_class"])
        require(isinstance(model.config, PretrainedConfig)
                and qualified(model.config) == manifest["base"]["config_class"])
        expected = AutoConfig.from_pretrained(base_context["artifact_root"], local_files_only=True,
                                              trust_remote_code=False).to_dict()
        actual = model.config.to_dict()
        # Trainer disables caching during training; inference uses a fresh config.
        require(actual.get("use_cache") is False)
        excluded = set(_REMOVED) | {"gadsby_model_origin", "use_cache"}
        project = lambda value: json.dumps({key: item for key, item in value.items() if key not in excluded},
                                           sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        require(project(actual) == project(expected))
        require(getattr(model.config, "gadsby_model_origin", None) == training_report["model_origin"])
        require(model.config._attn_implementation == "sdpa" and not model.training)
        require(not getattr(model, "peft_config", None) and not getattr(model, "_hf_peft_config_loaded", False))
        require(not getattr(model, "is_loaded_in_4bit", False) and not getattr(model, "is_loaded_in_8bit", False))
        require(getattr(model, "hf_quantizer", None) is None
                and getattr(model.config, "quantization_config", None) is None)
        state = model.state_dict()
        require(bool(state))
        for tensor in state.values():
            require(tensor.device.type == "cuda")
            if tensor.is_floating_point():
                require(tensor.dtype == torch.bfloat16)
        require(all(not parameter.requires_grad for parameter in model.parameters()))

    def clock(self):
        return time.monotonic()

    def measure_start(self):
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return time.monotonic()

    def measure_end(self, handle):
        import torch
        torch.cuda.synchronize()
        elapsed = time.monotonic() - handle
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid native measurement")
        return elapsed, torch.cuda.max_memory_allocated()

    def release(self, model):
        import torch
        # The caller drops the final reference before loading the next actor.
        model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
