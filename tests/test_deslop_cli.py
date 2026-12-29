"""Unit tests for the Gadsby-Gemma4 v1.1 Markdown linter, lossless masker, router, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from cli.deslop import (
    classify_section_route,
    lint_markdown,
    looks_truncated,
    mask_markdown_full,
    reattach_verbatim_anchor_links,
    split_cohesive_chunks,
    split_document_sections,
    unmask_markdown_full,
)
from cli.main import main as cli_main


def test_lossless_mask_unmask_urls_code_tables_images():
    links = " ".join(f"[Ref {i}](https://example.com/path/{i}?q=a&b={i})" for i in range(1, 15))
    doc = (
        "## Architecture Overview\n\n"
        f"Here are fourteen citations: {links}.\n\n"
        "![Diagram](https://cdn.example.com/arch.png)\n\n"
        "| Tier | Latency |\n|---|---|\n| Mini | 12ms |\n\n"
        "```python\n## Not a heading inside code!\nx = 'https://keep.me/verbatim'\n```\n\n"
        "<figure><img src=\"https://cdn.example.com/fig.png\"/></figure>\n"
    )
    masked, umap, bmap = mask_markdown_full(doc)
    assert len(umap) == 14
    assert "[[CODE_BLOCK_" in masked
    assert "[[ASSET_BLOCK_" in masked
    assert "https://example.com/path/14" not in masked
    restored = unmask_markdown_full(masked, umap, bmap)
    assert restored == doc


def test_reattach_verbatim_anchor_links():
    orig = "[A February 2026 Cambridge/MIT study](https://harperfoley.com/post) examined four agents."
    cand = "A February 2026 Cambridge/MIT study cataloged the full index and found four agents."
    fixed = reattach_verbatim_anchor_links(orig, cand)
    assert "[A February 2026 Cambridge/MIT study](https://harperfoley.com/post)" in fixed


def test_split_document_preserves_frontmatter_header_and_code_fences():
    doc = (
        "---\ntitle: Test Post\ndate: 2026-12-28\n---\n\n"
        "# Test Post Title\n\n*By Anthony Maio*\n\n---\n\n"
        "## First Section\n\n"
        "```bash\n## comment inside bash block\necho hi\n```\n\n"
        " Clean prose paragraph with clear empirical claims and active verbs throughout.\n\n"
        "## Second Section\n\n"
        "**Detail:** First block — with em-dash.\n\n**ELI5:** Second block.\n"
    )
    fm, segs = split_document_sections(doc)
    assert fm.startswith("---\ntitle: Test Post")
    assert segs[0]["kind"] == "header_passthrough"
    prose_secs = [s for s in segs if s["kind"] == "section"]
    assert len(prose_secs) == 2
    assert "## comment inside bash block" in prose_secs[0]["markdown"]


def test_route_classification_and_chunking():
    clean_md = (
        "## Kernel Timing\n\n"
        "We measured sixty thousand CUDA kernels across four hopper nodes and logged warp occupancy."
    )
    assert classify_section_route(clean_md)["route"] == "passthrough"

    tmpl_md = "## Item 1\n\n**Detail:** Model shipped.\n\n**ELI5:** Simple summary."
    assert classify_section_route(tmpl_md)["route"] == "structural_aggressive"

    essay_paras = "\n\n".join(
        [f"Paragraph {i} examines semiconductor export filings and statutory waivers in detail. " * 5 for i in range(6)]
    )
    essay_md = "## Export Controls\n\n" + essay_paras + " -- with one dash."
    assert classify_section_route(essay_md)["route"] == "cohesive_surgical"
    chunks = split_cohesive_chunks(essay_md, target_max_words=230)
    assert len(chunks) >= 2
    assert chunks[0].startswith("## Export Controls")


def test_looks_truncated_handles_hr_and_citation_tail():
    assert not looks_truncated("Complete paragraph ending cleanly.\n\n---")
    assert not looks_truncated("Body paragraph.\n\n[OpenAI Release Notes](https://openai.com/news)")
    assert looks_truncated("Truncated mid-URL [Federal Register](https://www.govinfo")


def test_gadsby_lint_cli_and_json_report(tmp_path: Path):
    md_file = tmp_path / "sample.md"
    md_file.write_text(
        "# Sample\n\nNo hype. No filler. Just the signal — revolutionizing the landscape, unlocking value.\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "lint.json"
    rc = cli_main(["lint", str(md_file), "--json", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["deslopper_total"] >= 2
    assert lint_markdown(Path("docs/huggingface/MODEL_CARD.md").read_text(encoding="utf-8"))["deslopper_total"] == 0


def test_ollama_and_openai_compat_backends_and_modelfile(tmp_path: Path, monkeypatch):
    import cli.backends as backends

    mf_path = tmp_path / "Modelfile"
    assert cli_main(["modelfile", "--gguf", "./gadsby-q4.gguf", "-o", str(mf_path)]) == 0
    mf_txt = mf_path.read_text(encoding="utf-8")
    assert "FROM ./gadsby-q4.gguf" in mf_txt
    assert 'PARAMETER stop "<turn|>"' in mf_txt

    def fake_post(url: str, payload: dict, headers=None, timeout: int = 300) -> dict:
        prompt = payload["messages"][0]["content"]
        # Extract the masked URL token from the prompt so we verify lossless URL restoration end-to-end
        import re

        m = re.search(r"https://u\.gadsby/\d+", prompt)
        utok = m.group(0) if m else "https://u.gadsby/1"
        reply = (
            "## Kernel Benchmarks\n\n"
            f"We profiled sixty thousand CUDA kernels on four Hopper nodes and published the trace ([benchmark data]({utok}))."
        )
        if url.endswith("/api/chat"):
            return {"message": {"content": reply + "<turn|>"}}
        return {"choices": [{"message": {"content": "<|thought>plan<thought|>" + reply}}]}

    monkeypatch.setattr(backends, "_http_post_json", fake_post)

    in_md = tmp_path / "slop_post.md"
    in_md.write_text(
        "## **1) Kernel Benchmarks**\n\n"
        "**Detail:** We profiled 60,000 CUDA kernels — unlocking seamless scale ([benchmark data](https://example.org/traces?run=42&utm=sub)).\n\n"
        "**ELI5:** Fast GPUs.\n",
        encoding="utf-8",
    )

    out_ollama = tmp_path / "clean_ollama.md"
    rep_json = tmp_path / "report.json"
    rc1 = cli_main(
        [
            "deslop",
            str(in_md),
            "-o",
            str(out_ollama),
            "--backend",
            "ollama",
            "--ollama-model",
            "gadsby:latest",
            "--report-json",
            str(rep_json),
        ]
    )
    assert rc1 == 0
    repaired_txt = out_ollama.read_text(encoding="utf-8")
    assert "https://example.org/traces?run=42&utm=sub" in repaired_txt
    assert "u.gadsby" not in repaired_txt
    assert lint_markdown(repaired_txt)["deslopper_total"] == 0

    out_oai = tmp_path / "clean_oai.md"
    rc2 = cli_main(
        [
            "deslop",
            str(in_md),
            "-o",
            str(out_oai),
            "--backend",
            "openai-compat",
            "--api-base",
            "http://127.0.0.1:1234/v1",
        ]
    )
    assert rc2 == 0
    assert "https://example.org/traces?run=42&utm=sub" in out_oai.read_text(encoding="utf-8")


def test_surgical_mode_preserves_newsletter_callout_labels_and_clean_paragraphs(tmp_path: Path, monkeypatch):
    import cli.backends as backends

    calls = []

    def fake_post(url: str, payload: dict, headers=None, timeout: int = 300) -> dict:
        calls.append(payload["messages"][0]["content"])
        return {"message": {"content": "Engineers logged every routed model call across 1,071 tests to prevent regressions.<turn|>"}}

    monkeypatch.setattr(backends, "_http_post_json", fake_post)

    newsletter_md = (
        "## 1. Checkpoint Item\n\n"
        "**Detail:** Engineers logged every routed model call across 1,071 tests, preventing silent regressions.\n\n"
        "**ELI5:** Ask Opus 5.6 for a tokenizer script and you can get Opus 5.5 instead.\n\n"
        "**Product Impact:** Log which model answered each request before Friday afternoon.\n\n"
        "**Source:** [Post A](https://x.com/a/1) · [Post B](https://x.com/b/2)\n"
    )
    in_md = tmp_path / "checkpoint.md"
    in_md.write_text(newsletter_md, encoding="utf-8")
    out_md = tmp_path / "checkpoint.surgical.md"

    rc = cli_main(["deslop", str(in_md), "-o", str(out_md), "--mode", "surgical", "--backend", "ollama"])
    assert rc == 0
    res = out_md.read_text(encoding="utf-8")
    # Only the 1 dirty paragraph (`Detail:` with trailing `-ing`) should trigger an LLM call!
    assert len(calls) == 1
    assert "**Detail:**" not in calls[0]
    assert "**Detail:** Engineers logged every routed model call across 1,071 tests to prevent regressions." in res
    assert "**ELI5:** Ask Opus 5.6 for a tokenizer script and you can get Opus 5.5 instead." in res
    assert "**Product Impact:** Log which model answered each request before Friday afternoon." in res
    assert "**Source:** [Post A](https://x.com/a/1), [Post B](https://x.com/b/2)" in res
    assert lint_markdown(res)["deslopper_total"] == 0
    assert lint_markdown(res)["trailing_ing_count"] == 0


