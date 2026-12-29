"""Prepare the pinned Smaug release in a fresh Colab VM."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

MODEL = "abacusai/Smaug-AI-Text-Detector-E4B"
REV = "b8060e1fef0bf5241991cd0a4dccdfd3a4820dd9"
CODE = {
    "modeling_detector.py": "73683a5010a0e865a5d6dd7f48143a6a6a5acb86d48680f599d8912470b15d13",
    "configuration_detector.py": "f197cf3497051b3e791d76cd8ccf4ba04aadd1ad7e10efc011bb78d30f827a8a",
    "scoring.py": "38fd0d3c1070f8d54cc89497a1054328c3d425a86c7fd2b9a19b3756b2b0665e",
}


def verify():
    for name, expected in CODE.items():
        if hashlib.sha256((Path("smaug") / name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)


if __name__ == "__main__":
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv"], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers==5.23.0"], check=True
    )
    from huggingface_hub import snapshot_download

    print("Fetching", MODEL, REV, flush=True)
    snapshot_download(
        MODEL,
        revision=REV,
        token=False,
        local_dir="smaug",
        allow_patterns=["*.json", "*.safetensors", *CODE],
    )
    verify()
    print("Snapshot ready", flush=True)
