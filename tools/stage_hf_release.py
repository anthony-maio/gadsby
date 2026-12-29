"""Stage Gadsby-Gemma4 v1.1 for Hugging Face Hub upload and audit training-set license provenance.

Verifies an explicit allowlist of public first-party Apache-2.0 source tags, records SHA-256
digests of the staged LoRA adapters, and returns a non-zero exit code whenever the provenance
gate refuses staging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs/gadsby-gemma4-apache2"
MODEL_CARD = ROOT / "docs/huggingface/MODEL_CARD.md"

ALLOWED_PUBLIC_SOURCE_TAGS = {
    "substack_aggressive",
    "substack_surgical",
    "substack_clean_restraint",
    "first_party_public",
}
NONCOMMERCIAL_TAGS_PREFIX = ("general_",)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_sft_provenance(sft_path: Path) -> dict:
    rows = [json.loads(ln) for ln in sft_path.open(encoding="utf-8") if ln.strip()]
    nc_rows = []
    disallowed_rows = []
    clean_rows = []
    for r in rows:
        stag = str(r.get("source_tag", ""))
        lic = str(r.get("license", "")).lower()
        if stag.startswith(NONCOMMERCIAL_TAGS_PREFIX) or "nc" in lic:
            nc_rows.append(r)
        elif stag in ALLOWED_PUBLIC_SOURCE_TAGS and "private" not in stag.lower():
            clean_rows.append(r)
        else:
            disallowed_rows.append(r)
    return {
        "total": len(rows),
        "apache2_clean_rows": clean_rows,
        "noncommercial_count": len(nc_rows),
        "disallowed_source_count": len(disallowed_rows),
        "clean_by_tag": dict(Counter(r["source_tag"] for r in clean_rows)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit provenance and stage Gadsby-Gemma4 v1.1 for Hugging Face Hub.")
    ap.add_argument("--sft-data", default=str(RUN_DIR / "sft_train_apache2_masked.jsonl"))
    ap.add_argument("--adapters-dir", default=str(RUN_DIR))
    ap.add_argument("--stage-dir", default=str(ROOT / "runs/hf-release-staging"))
    ap.add_argument("--export-apache2-dataset", action="store_true", help="Write Apache-2.0 clean-room SFT JSONL")
    ap.add_argument(
        "--allow-research-lane",
        action="store_true",
        help="Acknowledge checkpoint includes non-public or NC research rows (stage for private preview only)",
    )
    args = ap.parse_args()

    sft_path = Path(args.sft_data)
    if not sft_path.exists():
        print(f"[PROVENANCE GATE] Missing training provenance dataset: {sft_path}")
        return 1

    audit = audit_sft_provenance(sft_path)
    print("=== Gadsby-Gemma4 Training Provenance Audit ===")
    print(f"  Total SFT rows                 : {audit['total']}")
    print(f"  Public Apache-2.0 eligible rows: {len(audit['apache2_clean_rows'])} {audit['clean_by_tag']}")
    print(f"  Non-commercial research rows   : {audit['noncommercial_count']}")
    print(f"  Other non-allowlisted rows     : {audit['disallowed_source_count']}")

    if args.export_apache2_dataset:
        clean_out = sft_path.with_name("sft_train_apache2_clean.jsonl")
        with clean_out.open("w", encoding="utf-8") as f:
            for r in audit["apache2_clean_rows"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Exported {len(audit['apache2_clean_rows'])} clean-room public SFT rows -> {clean_out}")

    if (audit["noncommercial_count"] > 0 or audit["disallowed_source_count"] > 0) and not args.allow_research_lane:
        print(
            "\n[PROVENANCE GATE] Refusing to stage public Apache-2.0 weights: dataset contains "
            "non-allowlisted or non-commercial rows."
        )
        return 1

    adir = Path(args.adapters_dir)
    # Verify that the dataset sits in the same training run directory as the adapters unless overridden
    if not args.allow_research_lane and sft_path.resolve().parent != adir.resolve():
        print(
            f"\n[PROVENANCE GATE] Refusing to stage: dataset {sft_path} does not belong to adapters directory {adir}."
        )
        return 1

    sdir = Path(args.stage_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL_CARD, sdir / "README.md")

    adapter_hashes: dict[str, str] = {}
    for sub in ("adapter_sft", "adapter_dpo"):
        src_sub = adir / sub
        weights_file = src_sub / "adapter_model.safetensors"
        if not weights_file.exists():
            print(f"[PROVENANCE GATE] Missing adapter weights: {weights_file}")
            return 1
        dst_sub = sdir / sub
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        shutil.copytree(src_sub, dst_sub)
        adapter_hashes[sub] = sha256_file(dst_sub / "adapter_model.safetensors")

    router_cfg = {
        "version": "1.1.0",
        "base_model": "google/gemma-4-E4B-it",
        "nli_validator": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "adapters": {"surgical": "adapter_sft", "aggressive": "adapter_dpo"},
        "adapter_sha256": adapter_hashes,
        "dataset_sha256": sha256_file(sft_path),
        "routing": {
            "passthrough": "0 deslopper tells, 0 trailing -ing, 0 `--`, no template/bold-bullet walls",
            "structural_aggressive": "has template markers, >=2 bold-bullets, >=2 error tells, or >=18.0 slop/1kw",
            "cohesive_surgical": "paragraph-group chunking (~230w) across adapter_sft + adapter_dpo",
        },
        "provenance_lane": (
            "research-nc-preview"
            if (audit["noncommercial_count"] > 0 or audit["disallowed_source_count"] > 0)
            else "apache-2.0-clean"
        ),
    }
    (sdir / "gadsby_router_config.json").write_text(json.dumps(router_cfg, indent=2), encoding="utf-8")
    print(f"\nStaged Hugging Face bundle -> {sdir}")
    for p in sorted(sdir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(sdir)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
