"""Stage and audit a clean Apache-2.0 source tree for `github.com/anthony-maio/gadsby`.

Ensures the public GitHub repository contains only audited Apache-2.0 source code, tests,
synthetic Apache-2.0 fixtures, and public study reports, with zero credentials or oversized
artifacts. Optional private deny-list regexes can be supplied via `--deny-patterns-file` or
the `GADSBY_DENY_PATTERNS_FILE` environment variable (kept outside the repository).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "runs/github-release-repo"

ROOT_FILES = [
    "LICENSE",
    "MANIFEST.in",
    "README.md",
    "pyproject.toml",
    ".gitignore",
]

FULL_DIRS = [
    ".github",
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

SECRET_PATTERNS = [
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


def load_deny_patterns(deny_file: Path | None) -> list[re.Pattern[str]]:
    patterns = list(SECRET_PATTERNS)
    if deny_file and deny_file.exists():
        for raw in deny_file.read_text(encoding="utf-8").splitlines():
            pat = raw.strip()
            if pat and not pat.startswith("#"):
                patterns.append(re.compile(pat, re.IGNORECASE))
    return patterns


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


def _rm_readonly(func, path, _exc):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage and audit a clean Apache-2.0 source tree for GitHub.")
    ap.add_argument(
        "--deny-patterns-file",
        default=os.environ.get("GADSBY_DENY_PATTERNS_FILE", ""),
        help="Optional path to an untracked file of line-separated regex patterns to reject.",
    )
    args = ap.parse_args()
    deny_path = Path(args.deny_patterns_file) if args.deny_patterns_file else None
    patterns = load_deny_patterns(deny_path)

    if STAGE.exists():
        shutil.rmtree(STAGE, onexc=_rm_readonly)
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

    # Audit every staged file (including this script) for size, JSONL license provenance, and deny patterns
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

        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for pat in patterns:
            m = pat.search(txt)
            if m:
                raise RuntimeError(f"Denied pattern matched in {rel}")

    print(f"Staged clean Apache-2.0 repository at {STAGE}")
    print(f"  Files: {n_files} | Total size: {total_bytes / 1e6:.2f} MB | Provenance & secret audit: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
