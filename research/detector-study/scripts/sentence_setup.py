"""Environment preparation for the isolated sentence editing run."""

import os
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

if __name__ == "__main__":
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    if Path("/content").is_dir() and any(
        d.name == "torchao" and d.version == "0.10.0" for d in distributions()
    ):
        # Colab bundles this optional package. PEFT rejects that particular build.
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv"], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers==5.23.0", "peft==0.21.3"],
        check=True,
    )
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL,
        revision=REV,
        token=False,
        local_dir="qwen",
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )
    import peft
    from transformers import AutoTokenizer

    print(peft.__version__)
    tok = AutoTokenizer.from_pretrained("qwen", local_files_only=True)
    assert tok.chat_template and tok.eos_token_id == 151645
    Path("ready").touch()
    print("Qwen ready", flush=True)
