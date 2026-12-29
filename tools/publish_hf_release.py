"""Verify provenance + bundle contents and upload `runs/hf-release-staging/` to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def load_hf_token() -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for p in (Path.home() / ".cache/huggingface/token", Path("/mnt/c/Users/Ant/.cache/huggingface/token")):
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    raise RuntimeError("No Hugging Face token found in HF_TOKEN or ~/.cache/huggingface/token")


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload staged Apache-2.0 Gadsby-Gemma4 v1.1 bundle to Hugging Face Hub.")
    ap.add_argument("--repo-id", default="anthonym21/gadsby-gemma4-v1")
    ap.add_argument("--stage-dir", default=str(ROOT / "runs/hf-release-staging"))
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    sdir = Path(args.stage_dir)
    rcfg = json.loads((sdir / "gadsby_router_config.json").read_text(encoding="utf-8"))
    if rcfg.get("provenance_lane") != "apache-2.0-clean":
        raise RuntimeError(f"Refusing public upload: provenance_lane is {rcfg.get('provenance_lane')!r}")

    required = [
        "README.md",
        "gadsby_router_config.json",
        "adapter_dpo/adapter_config.json",
        "adapter_dpo/adapter_model.safetensors",
        "adapter_sft/adapter_config.json",
        "adapter_sft/adapter_model.safetensors",
        "gadsby-gemma4-e4b-q4_k_m.gguf",
        "gadsby-gemma4-e4b-surgical-q4_k_m.gguf",
        "Modelfile",
        "Modelfile.surgical",
    ]
    for rel in required:
        fp = sdir / rel
        if not fp.exists() or fp.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty required release artifact: {fp}")

    print(f"Verified all {len(required)} required release files in {sdir}:")
    for rel in required:
        fp = sdir / rel
        print(f"  {rel:44s} {fp.stat().st_size:>14,d} bytes")

    tok = load_hf_token()
    api = HfApi(token=tok)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    url = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(sdir),
        commit_message="Release Gadsby-Gemma4 v1.1 (Apache-2.0 Dual Rank-16 LoRA + Q4_K_M GGUF + Ollama Modelfiles)",
    )
    print(f"Uploaded cleanly to https://huggingface.co/{args.repo_id} ({url})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
