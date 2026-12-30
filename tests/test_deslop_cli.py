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


def test_aggressive_empty_and_truncated_replies_keep_original():
    from cli.deslop import BaseGadsbyEngine

    class StubEngine(BaseGadsbyEngine):
        def __init__(self, reply: str):
            self.reply = reply
            self.nli = None

        def _generate_candidates(self, adapter_role, user_prompt, masked_md, n_sampled=0, temp=0.65, seed=0):
            return [{"adapter": adapter_role, "greedy": n_sampled == 0, "masked_text": self.reply}]

    orig = (
        "## **1) Pipeline**\n\n"
        "**Detail:** We benchmarked 60,000 kernels — unlocking seamless scale ([trace](https://example.org/t)).\n\n"
        "```python\ndef run():\n    return 42\n```"
    )
    # Empty reply must never delete the section
    res_empty = StubEngine("").rewrite_section(orig, mode="aggressive")
    assert res_empty["text"] == orig
    assert res_empty["fallback_kept_original"] is True

    # Truncated reply dropping URL and code block must keep original
    res_trunc = StubEngine("We benchmarked kernels and dropped the link and code.").rewrite_section(orig, mode="aggressive")
    assert res_trunc["text"] == orig
    assert res_trunc["fallback_kept_original"] is True


def test_cohesive_route_rejects_high_contradiction_nli():
    from cli.deslop import BaseGadsbyEngine

    class ContradictingNli:
        def score_pair(self, orig_md: str, cand_md: str) -> dict:
            return {
                "fidelity_mode": "deberta_nli",
                "fwd_mean": 0.20,
                "fwd_min": 0.10,
                "rev_mean": 0.15,
                "max_contra": 0.99,
                "anchor_recall": 1.0,
                "composite": 0.05,
            }

    class StubNliEngine(BaseGadsbyEngine):
        def __init__(self):
            self.nli = ContradictingNli()

        def _generate_candidates(self, adapter_role, user_prompt, masked_md, n_sampled=0, temp=0.65, seed=0):
            return [
                {
                    "adapter": adapter_role,
                    "greedy": n_sampled == 0,
                    "masked_text": "The opposite claim happened completely without any dash.",
                }
            ]

    orig = (
        "## Policy Note\n\n"
        "Export filings track GPU shipments across four regions -- with quarterly updates."
    )
    res = StubNliEngine().rewrite_section(orig, mode="auto")
    assert res["route"] == "cohesive_surgical"
    assert res["text"] == orig
    assert res["fallback_kept_original"] is True


def test_long_section_with_indented_python_code_preserves_indentation():
    from cli.deslop import BaseGadsbyEngine

    class NoOpEngine(BaseGadsbyEngine):
        def _generate_candidates(self, *args, **kwargs):
            raise AssertionError("Clean long section must not invoke model")

    body_para = (
        "Engineers measured memory bandwidth across sixteen GPU nodes and logged every allocation "
        "in the profiler trace for offline inspection."
    )
    py_block = "```python\ndef compute(items):\n    total = 0\n    for x in items:\n        total += x\n    return total\n```"
    doc = "## Long Technical Section\n\n" + "\n\n".join([body_para] * 35) + "\n\n" + py_block + "\n\n" + body_para + "\n"
    assert len(doc.split()) > 680

    rep = NoOpEngine().rewrite_document(doc, mode="auto", doc_name="long.md")
    assert "    total = 0\n    for x in items:\n        total += x\n    return total" in rep["repaired_markdown"]


def test_nested_fences_and_surgical_indented_list_continuations_preserved():
    from cli.deslop import BaseGadsbyEngine

    nested = "````markdown\nOuter example:\n```python\ndef f():\n    return 1\n```\n````\n"
    masked, umap, bmap = mask_markdown_full(nested)
    assert masked.strip().startswith("[[CODE_BLOCK_")
    assert unmask_markdown_full(masked, umap, bmap) == nested

    class PassthroughStub(BaseGadsbyEngine):
        def _generate_candidates(self, adapter_role, user_prompt, masked_md, n_sampled=0, temp=0.65, seed=0):
            return [{"adapter": adapter_role, "greedy": True, "masked_text": "This paragraph has an ASCII dash, so fix only this line."}]

    doc = (
        "- First item with clean text.\n\n"
        "  Indented continuation paragraph that must keep its two leading spaces.\n\n"
        "    indented_code = 1\n    indented_code += 2\n\n"
        "This paragraph has an ASCII dash -- fix only this line."
    )
    res = PassthroughStub().rewrite_section(doc, mode="surgical")
    assert "\n\n  Indented continuation paragraph that must keep its two leading spaces.\n\n" in res["text"]
    assert "    indented_code = 1\n    indented_code += 2" in res["text"]
    assert "This paragraph has an ASCII dash, so fix only this line." in res["text"]


def test_complex_links_parens_titles_relative_reference_and_bare():
    from cli.deslop import extract_all_links

    md = (
        'See [Wiki](https://en.wikipedia.org/wiki/Gadsby_(novel) "Gadsby novel"), '
        "[Guide](./docs/guide.md), "
        "[Spec][spec-ref], and bare https://example.com/path_(1)?a=1.\n\n"
        '[spec-ref]: https://spec.example.org/v1 "Spec"\n'
    )
    links = set(extract_all_links(md))
    assert "https://en.wikipedia.org/wiki/Gadsby_(novel)" in links
    assert "./docs/guide.md" in links
    assert "ref:spec-ref" in links
    assert "https://spec.example.org/v1" in links
    assert "https://example.com/path_(1)?a=1" in links

    masked, umap, bmap = mask_markdown_full(md)
    assert "en.wikipedia.org" not in masked
    assert "./docs/guide.md" not in masked
    assert "example.com/path_" not in masked
    assert unmask_markdown_full(masked, umap, bmap) == md


def test_html_report_escapes_script_tag_and_http_backend_localhost_guard(tmp_path: Path, monkeypatch):
    import pytest
    from cli.backends import HttpGadsbyEngine
    from cli.deslop import render_batch_html_report

    html = render_batch_html_report(
        [
            {
                "doc_name": "xss</script><script>alert(1)</script>.md",
                "before": {"n_prose_words": 10, "deslopper_total": 1, "trailing_ing_count": 0},
                "after": {"n_prose_words": 10, "deslopper_total": 0, "trailing_ing_count": 0},
                "urls_preserved": "0/0",
                "word_edit_pct": 0.0,
                "mean_nli_composite": None,
                "mean_anchor_recall": 1.0,
                "sections": [],
            }
        ]
    )
    assert "</script><script>alert(1)</script>" not in html
    assert "\\u003c/script\\u003e" in html

    # openai-compat must NOT silently pick up OPENAI_BASE_URL / OPENAI_API_KEY and must reject remote URLs by default
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-use")
    eng = HttpGadsbyEngine(backend="openai-compat")
    assert eng.api_base == "http://127.0.0.1:1234/v1"
    assert eng.api_key == "local"

    with pytest.raises(ValueError, match="non-localhost"):
        HttpGadsbyEngine(backend="openai-compat", api_base="https://api.openai.com/v1")

    remote_eng = HttpGadsbyEngine(backend="openai-compat", api_base="https://api.openai.com/v1", allow_remote_api=True)
    assert remote_eng.api_base == "https://api.openai.com/v1"

    # HTTP backend reports anchor_only fidelity with nli_composite=None (never mislabeled as NLI)
    rep = eng.rewrite_document("## Clean\n\nSimple direct prose with zero tells.\n", mode="auto", doc_name="clean.md")
    assert rep["fidelity_mode"] == "anchor_only"
    assert rep["mean_nli_composite"] is None
    assert rep["mean_anchor_recall"] == 1.0


def test_lint_fail_on_slop_and_recursive_flag(tmp_path: Path, capsys):
    (tmp_path / "clean.md").write_text("# Clean\n\nDirect technical prose with concrete measurements.\n", encoding="utf-8")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "sloppy.md").write_text("# Slop\n\nNo hype. No filler. Just the signal — unlocking value.\n", encoding="utf-8")

    # Non-recursive sees only clean.md -> exit 0 even with --fail-on-slop, and prints skipped subdir note
    rc_top = cli_main(["lint", str(tmp_path), "--fail-on-slop"])
    out_top = capsys.readouterr().out
    assert rc_top == 0
    assert "skipped 1 Markdown file(s) in subdirectories" in out_top

    # Recursive sees nested/sloppy.md -> exits 1 with --fail-on-slop
    rc_rec = cli_main(["lint", str(tmp_path), "--recursive", "--fail-on-slop"])
    assert rc_rec == 1


def test_blockquote_shield_preserves_quoted_specimens_verbatim():
    quote = (
        "> **Before:**\n"
        "> - **Random sampling:** Evaluate traces — ensuring seamless quality.\n"
        "> - **Stratified sampling:** Divide traces proportionally, unlocking value."
    )
    doc = (
        "## Case A\n\n"
        "Here is the quoted before-and-after specimen from the audit.\n\n"
        f"{quote}\n\n"
        "And here is the clean closing observation.\n"
    )
    masked, umap, bmap = mask_markdown_full(doc)
    assert "[[ASSET_BLOCK_" in masked
    assert "ensuring seamless quality" not in masked
    assert unmask_markdown_full(masked, umap, bmap) == doc
    # In auto mode, tells inside a shielded blockquote must not trigger rewriting of clean surrounding prose
    assert classify_section_route(masked, requested_mode="auto")["route"] == "passthrough"


def test_aggressive_mode_honors_zero_tell_prose():
    clean_prose = (
        "## Introduction\n\n"
        "Over the past year I published eighty-two articles on this publication. "
        "Some were written at two in the morning after reading traces. "
        "Others started as rough notes expanded under deadline pressure."
    )
    assert classify_section_route(clean_prose, requested_mode="auto")["route"] == "passthrough"
    assert classify_section_route(clean_prose, requested_mode="surgical")["route"] == "passthrough"
    assert classify_section_route(clean_prose, requested_mode="aggressive")["route"] == "structural_aggressive"




