"""Verify a downloaded round two archive and make a portable adapter."""

import hashlib
import json
import zipfile
from pathlib import Path

from sentence_r2_data import OUT, PARENT, WORK


def unpack():
    with zipfile.ZipFile(WORK / "sentence-run.zip") as z:
        files = {
            "base.jsonl",
            "prior.jsonl",
            "lora.jsonl",
            "loss.jsonl",
            "run.json",
            "adapter/adapter_config.json",
            "adapter/adapter_model.safetensors",
        }
        assert set(z.namelist()) == files and z.testzip() is None
        meta = json.loads(z.read("run.json"))
        assert (
            meta["parent_hash"] == PARENT and meta["steps"] == 108 and meta["trainable"] == 6422528
        )
        for file in ("train", "eval"):
            assert (
                meta[file + "_hash"]
                == hashlib.sha256((WORK / (file + ".jsonl")).read_bytes()).hexdigest()
            )
        for file in files:
            dest = (WORK if file.startswith("adapter/") else OUT) / file
            dest.parent.mkdir(exist_ok=True, parents=True)
            contents = z.read(file)
            if dest.exists():
                assert dest.read_bytes() == contents
            else:
                dest.write_bytes(contents)
    cfg = json.loads((WORK / "adapter/adapter_config.json").read_bytes())
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32
    cfg.update(base_model_name_or_path=meta["model"], revision=meta["revision"])
    weights = (WORK / "adapter/adapter_model.safetensors").read_bytes()
    whash = hashlib.sha256(weights).hexdigest()
    assert whash != PARENT
    print("Revised adapter", whash)
    folder = WORK / "gadsby-1.7b-sentence-r2"
    folder.mkdir(exist_ok=True)
    (folder / "adapter_model.safetensors").write_bytes(weights)
    (folder / "adapter_config.json").write_bytes(
        (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode()
    )
    (folder / "prompt.txt").write_bytes((meta["instruction"] + "\n").encode())
    (folder / "README.md").write_bytes(
        f"""# Gadsby sentence editor, round 2

Noncommercial research only. Derived from EditLens, CC BY-NC-SA 4.0.
Source and attribution: https://huggingface.co/datasets/pangram/editlens_iclr

Load the adapter once on {meta["model"]} at {meta["revision"]}.
This adapter already contains the round 1 updates. Use Transformers {meta["transformers"]}
and PEFT {meta["peft"]}. Send prompt.txt as the system message and the full passage
as the user message. Wrap a single target sentence in <edit> and </edit>.
Use enable_thinking=False and add_generation_prompt=True in the chat template,
then greedy decoding with max_new_tokens=96. KEEP leaves the input unchanged.

The model can change facts or meaning. Check every proposed sentence against its context.
Use the accompanying comparison for results and limits.

Weight SHA-256 {whash}
Parent SHA-256 {PARENT}
""".encode()
    )
    with zipfile.ZipFile(Path(str(folder) + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("adapter_config.json", "adapter_model.safetensors", "prompt.txt", "README.md"):
            z.write(folder / name, name)
    print(meta)


if __name__ == "__main__":
    unpack()
