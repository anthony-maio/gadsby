"""Stage Gadsby-Gemma4 v1.1 for Hugging Face Hub upload and audit training-set license provenance.

Usage:
  # 1. Audit training provenance & export an Apache-2.0 clean-room training split (stripping CC-BY-NC EditLens + private memoir rows):
  python tools/stage_hf_release.py --export-apache2-dataset

  # 2. Stage adapter_sft/, adapter_dpo/, gadsby_router_config.json, and README.md into runs/hf-release-staging/:
  python tools/stage_hf_release.py --stage-dir runs/hf-release-staging --allow-research-lane
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs/gadsby-gemma4-v1"
MODEL_CARD = ROOT / "docs/huggingface/MODEL_CARD.md"

NONCOMMERCIAL_TAGS_PREFIX = ("general_",)
PRIVATE_MEMOIR_SLUGS = {"for-molly", "for_molly", "for-molly-memoir"}


def audit_sft_provenance(sft_path: Path) -> dict:
    rows = [json.loads(ln) for ln in sft_path.open(encoding="utf-8") if ln.strip()]
    nc_rows = []
    priv_rows = []
    clean_rows = []
    for r in rows:
        stag = r.get("source_tag", "")
        slug = r.get("slug", "").lower()
        if stag.startswith(NONCOMMERCIAL_TAGS_PREFIX):
            nc_rows.append(r)
        elif any(k in slug for k in ("molly",)):
            priv_rows.append(r)
        else:
            clean_rows.append(r)
    return {
        "total": len(rows),
        "apache2_clean_rows": clean_rows,
        "noncommercial_editlens_count": len(nc_rows),
        "private_memoir_count": len(priv_rows),
        "clean_by_tag": dict(Counter(r["source_tag"] for r in clean_rows)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit provenance and stage Gadsby-Gemma4 v1.1 for Hugging Face Hub.")
    ap.add_argument("--sft-data", default=str(RUN_DIR / "sft_train.jsonl"))
    ap.add_argument("--adapters-dir", default=str(RUN_DIR))
    ap.add_argument("--stage-dir", default=str(ROOT / "runs/hf-release-staging"))
    ap.add_argument("--export-apache2-dataset", action="store_true", help="Write Apache-2.0 clean-room SFT JSONL")
    ap.add_argument(
        "--allow-research-lane",
        action="store_true",
        help="Acknowledge current checkpoint includes 33 EditLens NC research rows (stage for private/NC preview)",
    )
    args = ap.parse_args()

    sft_path = Path(args.sft_data)
    audit = audit_sft_provenance(sft_path)
    print("=== Gadsby-Gemma4 Training Provenance Audit ===")
    print(f"  Total v1 SFT rows              : {audit['total']}")
    print(f"  Public Apache-2.0 eligible rows: {len(audit['apache2_clean_rows'])} {audit['clean_by_tag']}")
    print(f"  CC-BY-NC EditLens research rows: {audit['noncommercial_editlens_count']}")
    print(f"  Private memoir voice rows      : {audit['private_memoir_count']}")

    if args.export_apache2_dataset:
        clean_out = sft_path.with_name("sft_train_apache2_clean.jsonl")
        with clean_out.open("w", encoding="utf-8") as f:
            for r in audit["apache2_clean_rows"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Exported {len(audit['apache2_clean_rows'])} clean-room public SFT rows -> {clean_out}")

    if (audit["noncommercial_editlens_count"] > 0 or audit["private_memoir_count"] > 0) and not args.allow_research_lane:
        print(
            "\n[PROVENANCE GATE] Refusing to stage public Apache-2.0 weights without --allow-research-lane "
            "or a clean-room retrain on `sft_train_apache2_clean.jsonl` (~12 min on RTX 4080)."
        )
        return 0

    adir = Path(args.adapters_dir)
    sdir = Path(args.stage_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL_CARD, sdir / "README.md")

    for sub in ("adapter_sft", "adapter_dpo"):
        src_sub = adir / sub
        dst_sub = sdir / sub
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        shutil.copytree(src_sub, dst_sub)

    router_cfg = {
        "version": "1.1.0",
        "base_model": "google/gemma-4-E4B-it",
        "nli_validator": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "adapters": {"surgical": "adapter_sft", "aggressive": "adapter_dpo"},
        "routing": {
            "passthrough": "0 deslopper tells, 0 trailing -ing, 0 `--`, no template/bold-bullet walls",
            "structural_aggressive": "has template markers, >=2 bold-bullets, >=2 error tells, or >=18.0 slop/1kw",
            "cohesive_surgical": "paragraph-group chunking (~230w) across adapter_sft + adapter_dpo",
        },
        "provenance_lane": "research-nc-preview" if audit["noncommercial_editlens_count"] > 0 else "apache-2.0-clean",
    }
    (sdir / "gadsby_router_config.json").write_text(json.dumps(router_cfg, indent=2), encoding="utf-8")
    print(f"\nStaged Hugging Face bundle -> {sdir}")
    for p in sorted(sdir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(sdir)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
