"""Stage and audit a clean Apache-2.0 source tree for `github.com/anthony-maio/gadsby`.

Ensures the public GitHub repository contains zero historical 260 MiB loose blobs, zero
CC-BY-NC `EditLens` rows, zero private memoir text, and zero local credentials/run caches,
while leaving the local `D:\\Development\\gadsby\\.git` workspace history untouched.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "runs/github-release-repo"

ROOT_FILES = [
    "LICENSE",
    "README.md",
    "pyproject.toml",
    ".gitignore",
]

FULL_DIRS = [
    "cli",
    "actor",
    "critic",
    "data_pipeline",
    "configs",
    "examples",
    "requirements",
    "specs",
]

SELECTED_TOOLS = [
    "audit_environment.py",
    "build_apache2_masked_sft.py",
    "evaluate_editor.py",
    "export_gguf.py",
    "probe_critic_memory.py",
    "profile_rewards.py",
    "publish_hf_release.py",
    "run_research_pilot.py",
    "run_top10_substack_repair.py",
    "stage_github_release.py",
    "stage_hf_release.py",
    "train_apache2_clean.py",
]

SELECTED_TESTS = [
    "conftest.py",
    "test_actor.py",
    "test_cli.py",
    "test_cli_modeling.py",
    "test_critic.py",
    "test_data_pipeline.py",
    "test_deslop_cli.py",
    "test_editlens.py",
]

SELECTED_DOCS = [
    "docs/huggingface/MODEL_CARD.md",
    "docs/gadsby-paper-and-site-notes.md",
    "docs/substack-article-gadsby.md",
]

SELECTED_RESEARCH = [
    "research/detector-study/results/deslopper-pilot-1227/RESULTS.md",
    "research/detector-study/results/distill-v2-1224/RESULTS.md",
    "research/detector-study/results/gadsby-gemma4-v1/RESULTS.md",
    "research/detector-study/results/open-probe/RESULTS.md",
    "research/detector-study/results/smaug-1217/RESULTS.md",
    "research/detector-study/results/substack-pilot-1227/LEADERBOARD.md",
    "research/detector-study/results/substack-pilot-1227/RESULTS.md",
]

FORBIDDEN_PATTERNS = [
    re.compile(r"Malachia", re.IGNORECASE),
    re.compile(r"STELLARWIND", re.IGNORECASE),
    re.compile(r"Apogee Research", re.IGNORECASE),
    re.compile(r"Operation Harpoon", re.IGNORECASE),
    re.compile(r"Unit 504", re.IGNORECASE),
    re.compile(r"For Molly", re.IGNORECASE),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
]


def copy_clean_tree(src: Path, dst: Path) -> None:
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        if "__pycache__" in rel.parts or item.suffix in {".pyc", ".pyo"}:
            continue
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def main() -> int:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True, exist_ok=True)

    for fname in ROOT_FILES:
        shutil.copy2(ROOT / fname, STAGE / fname)

    for dname in FULL_DIRS:
        copy_clean_tree(ROOT / dname, STAGE / dname)

    (STAGE / "tools").mkdir(parents=True, exist_ok=True)
    for tname in SELECTED_TOOLS:
        shutil.copy2(ROOT / "tools" / tname, STAGE / "tools" / tname)

    (STAGE / "tests/fixtures").mkdir(parents=True, exist_ok=True)
    for tname in SELECTED_TESTS:
        shutil.copy2(ROOT / "tests" / tname, STAGE / "tests" / tname)
    for fx in (ROOT / "tests/fixtures").glob("*.jsonl"):
        shutil.copy2(fx, STAGE / "tests/fixtures" / fx.name)

    for rel_doc in SELECTED_DOCS + SELECTED_RESEARCH:
        src_p = ROOT / rel_doc
        if src_p.exists():
            dst_p = STAGE / rel_doc
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, dst_p)

    # Copy top-level study Python scripts (excluding duplicate vendored scripts/deslopper
    # and internal research-lane dataset assembly superseded by tools/build_apache2_masked_sft.py)
    excluded_study_scripts = {"gadsby_v1_build_dataset.py", "gadsby_v1_prepare_splits.py"}
    (STAGE / "research/detector-study/scripts").mkdir(parents=True, exist_ok=True)
    for py_script in (ROOT / "research/detector-study/scripts").glob("*.py"):
        if py_script.name in excluded_study_scripts:
            continue
        shutil.copy2(py_script, STAGE / "research/detector-study/scripts" / py_script.name)

    # Audit every staged file for size, JSONL license provenance, and forbidden patterns
    n_files = 0
    total_bytes = 0
    for fp in sorted(STAGE.rglob("*")):
        if not fp.is_file():
            continue
        n_files += 1
        sz = fp.stat().st_size
        total_bytes += sz
        rel = fp.relative_to(STAGE).as_posix()
        if sz > 5_000_000:
            raise RuntimeError(f"Refusing oversized file in GitHub staging ({sz} bytes): {rel}")

        if fp.suffix == ".jsonl":
            if not rel.startswith("tests/fixtures/"):
                raise RuntimeError(f"Unexpected .jsonl data file outside tests/fixtures/: {rel}")
            for line_no, raw in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if row.get("license") != "Apache-2.0" or not row.get("synthetic_fixture"):
                    raise RuntimeError(f"Non-Apache-2.0 fixture row in {rel}:{line_no}")

        if rel != "tools/stage_github_release.py":
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for pat in FORBIDDEN_PATTERNS:
                m = pat.search(txt)
                if m:
                    raise RuntimeError(f"Forbidden pattern {m.group(0)!r} matched in {rel}")

    print(f"Staged clean Apache-2.0 repository at {STAGE}")
    print(f"  Files: {n_files} | Total size: {total_bytes / 1e6:.2f} MB | Provenance & secret audit: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
