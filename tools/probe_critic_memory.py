"""Measure random-initialized ModernBERT training memory, not model quality.

Downloads only the public configuration. Run each batch size in a fresh
process. Uses FP32 parameters/AdamW states, BF16 autocast, SDPA, gradient
checkpointing, and four lightweight heads. No checkpoint is saved.
"""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="answerdotai/ModernBERT-large")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch_size, args.sequence_length, args.steps) < 1:
        parser.error("batch-size, sequence-length, and steps must be positive")

    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModel

    report = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "model": args.model, "weights": "random_initialization",
        "batch_size": args.batch_size, "sequence_length": args.sequence_length,
        "steps": args.steps, "torch": torch.__version__,
        "attention": "sdpa", "parameter_dtype": "float32",
        "autocast_dtype": "bfloat16", "gradient_checkpointing": True,
        "optimizer": "AdamW, foreach=False", "status": "not_run",
    }
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A CUDA device supporting BF16 is required")
        free, total = torch.cuda.mem_get_info()
        report.update(free_bytes_before=free, total_bytes=total)
        # WSL/WDDM can report more free memory through CUDA than nvidia-smi.
        # Use the lower reading when checking headroom on the shared GPU.
        planning_free = free
        try:
            query = subprocess.run(
                ["nvidia-smi", "--id=0", "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True,
            )
            smi_free = int(query.stdout.strip()) * 2**20
            report["nvidia_smi_free_bytes_before"] = smi_free
            planning_free = min(planning_free, smi_free)
        except (OSError, ValueError, subprocess.SubprocessError):
            report["nvidia_smi_free_bytes_before"] = None
        if planning_free < 8 * 2**30:
            report["status"] = "skipped_below_8_GiB_free"
        else:
            torch.manual_seed(42)
            config = AutoConfig.from_pretrained(args.model, trust_remote_code=False)
            config.reference_compile = False
            config._attn_implementation = "sdpa"
            report["config_revision"] = getattr(config, "_commit_hash", None)
            backbone = AutoModel.from_config(config, trust_remote_code=False).cuda()
            backbone.gradient_checkpointing_enable()
            heads = nn.ModuleDict({
                "token": nn.Linear(config.hidden_size, 3),
                "segment": nn.Linear(config.hidden_size, 15),
                "mixed": nn.Linear(config.hidden_size, 1),
                "humanizer": nn.Linear(config.hidden_size, 1),
            }).cuda()
            params = list(backbone.parameters()) + list(heads.parameters())
            report["parameters"] = sum(p.numel() for p in params)
            optimizer = torch.optim.AdamW(params, lr=1e-5, foreach=False)
            inputs = torch.randint(10, config.vocab_size,
                                   (args.batch_size, args.sequence_length), device="cuda")
            mask = torch.ones_like(inputs)
            token_labels = torch.zeros_like(inputs)
            segment_labels = torch.zeros(args.batch_size, device="cuda", dtype=torch.long)
            binary_labels = torch.zeros(args.batch_size, device="cuda")
            torch.cuda.reset_peak_memory_stats()
            durations = []
            for _ in range(args.steps):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden = backbone(input_ids=inputs, attention_mask=mask).last_hidden_state
                    pooled = hidden.mean(dim=1)
                    loss = nn.functional.cross_entropy(heads["token"](hidden).flatten(0, 1), token_labels.flatten())
                    loss = loss + nn.functional.cross_entropy(heads["segment"](pooled), segment_labels)
                    loss = loss + nn.functional.binary_cross_entropy_with_logits(heads["mixed"](pooled).squeeze(-1), binary_labels)
                    loss = loss + nn.functional.binary_cross_entropy_with_logits(heads["humanizer"](pooled.detach()).squeeze(-1), binary_labels)
                loss.backward()
                optimizer.step()
                torch.cuda.synchronize()
                durations.append(time.perf_counter() - start)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite loss")
            report.update(status="passed", step_seconds=durations,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except torch.OutOfMemoryError:
        report["status"] = "out_of_memory"
    except Exception as exc:  # noqa: BLE001 - persist a report for every probe failure
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:500])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
