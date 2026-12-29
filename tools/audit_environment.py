"""Report the active Python environment without printing credentials.

No package installation or model download. Use --probe-cuda for a small BF16
forward/backward check and --check-hf for an authenticated identity request.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

PACKAGES = (
    "torch", "transformers", "datasets", "peft", "trl", "accelerate",
    "vllm", "bitsandbytes", "flash-attn", "unsloth", "sentence-transformers",
    "huggingface-hub", "google-colab-cli",
)


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=20, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error_type": type(exc).__name__}


def hf_status(check):
    result = {"checked_online": check}
    try:
        from huggingface_hub import get_token

        token = get_token()
        result["token_resolvable"] = bool(token)
        if check and token:
            request = Request(
                "https://huggingface.co/api/whoami-v2",
                headers={"Authorization": "Bearer " + token},
            )
            with urlopen(request, timeout=15) as response:
                identity = json.load(response)
            result.update(status="valid", account=identity.get("name"))
        elif not token:
            result["status"] = "no_token"
        else:
            result["status"] = "not_checked"
    except Exception as exc:  # noqa: BLE001 - redact every credential-related failure
        # Error messages can contain request headers or credential paths.
        result.update(status="unavailable", error_type=type(exc).__name__)
    return result


def cuda_probe():
    try:
        import torch

        result = {
            "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "available": torch.cuda.is_available(),
        }
        if not result["available"]:
            return result
        result["bf16_supported"] = torch.cuda.is_bf16_supported()
        result["device"] = torch.cuda.get_device_name(0)
        result["compute_capability"] = list(torch.cuda.get_device_capability(0))
        result["free_bytes"], result["total_bytes"] = torch.cuda.mem_get_info()
        if result["bf16_supported"]:
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16,
                            requires_grad=True)
            (x @ x).float().square().mean().backward()
            torch.cuda.synchronize()
            result["bf16_backward_finite"] = bool(torch.isfinite(x.grad).all())
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        return result
    except Exception as exc:  # noqa: BLE001 - an unavailable probe must still produce an audit
        return {"error_type": type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probe-cuda", action="store_true")
    parser.add_argument("--check-hf", action="store_true")
    args = parser.parse_args()
    report = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(), "python": sys.version,
        "executable": sys.executable, "cpu_count": os.cpu_count(),
        "workspace_free_bytes": shutil.disk_usage(Path.cwd()).free,
        "packages": {name: version(name) for name in PACKAGES},
        "commands": {name: shutil.which(name) for name in
                     ("uv", "colab", "hf", "nvcc", "nvidia-smi", "ollama")},
        "gpu": command([
            "nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
            "--format=csv",
        ]),
        "nvcc": command(["nvcc", "--version"]),
        "hugging_face": hf_status(args.check_hf),
    }
    if args.probe_cuda:
        report["cuda_probe"] = cuda_probe()
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
