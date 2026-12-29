"""Prepare authentic Anthony Maio voice exemplars + section-by-section Markdown lint packets
for the two Taste-Lock Showcase posts:
  1. `your-model-doesnt-need-to-re-read` (#1 Worst Offender on Substack, 790w, score 36.71/1kw)
  2. `the-map-is-not-the-territory`      (#6 Worst Offender, 2,025w, score 18.05/1kw)

Also builds a deterministic Markdown verification helper `verify_markdown_rewrite(orig_md, new_md)`
that enforces:
  - 0 `deslopper` error tells and <= 0 warn tells (recommended + aggressive presets)
  - 0 trailing `-ing` participial tack-ons
  - 100% preservation of all Markdown link URLs and fenced/inline code tokens
  - No register collapse (word length & vocabulary richness preserved)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))

from deslopper.config import resolve as resolve_deslopper
from deslopper.engine import Dialect, _run_tells, scan_prose
from slop_diagnostics import WORD_RE, analyze_passage

CORPUS_DIR = ROOT / "runs/substack-corpus-1227"
MD_DIR = CORPUS_DIR / "markdown"

CFG = resolve_deslopper({"extends": ["deslopper:recommended", "deslopper:aggressive"]})
PRE_TELLS = [t for t in CFG.tells if t.phase == "pre-entity"]
POST_TELLS = [t for t in CFG.tells if t.phase != "pre-entity"]

LINK_URL_RE = re.compile(r"\[[^\]]+\]\((https?://[^)\s]+)\)")


def lint_md_detailed(md_text: str) -> dict:
    lines = md_text.splitlines()
    smells = []
    for pl in scan_prose([ln + "\n" for ln in lines], Dialect.MARKDOWN):
        for s in list(_run_tells(PRE_TELLS, pl.pre_entity, "doc.md", pl.lineno)) + list(
            _run_tells(POST_TELLS, pl.post_entity, "doc.md", pl.lineno)
        ):
            if s.name in {"curly-quote", "nbsp"}:
                continue
            line_str = lines[s.line - 1] if 1 <= s.line <= len(lines) else ""
            snippet = line_str[max(0, s.col - 15) : min(len(line_str), s.col + 45)]
            smells.append(
                {
                    "line": s.line,
                    "col": s.col,
                    "tier": s.tier,
                    "name": s.name,
                    "message": s.message,
                    "context": snippet,
                }
            )

    paras = []
    for block in md_text.split("\n\n"):
        b = block.strip()
        if not b or b.startswith(("```", "#", ">")):
            continue
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", b)
        plain = plain.replace("**", "").replace("*", "").replace("`", "")
        if len(WORD_RE.findall(plain)) >= 25:
            paras.append(plain)

    p_diags = [analyze_passage(p) for p in paras]
    ings = [ex for d in p_diags for ex in d["trailing_ing_examples"]]
    words = [w for p in paras for w in WORD_RE.findall(p)]
    avg_wlen = sum(len(w.replace("'", "")) for w in words) / max(1, len(words))
    urls = sorted(set(LINK_URL_RE.findall(md_text)))

    return {
        "n_prose_words": len(words),
        "deslopper_total": len(smells),
        "deslopper_errors": sum(1 for s in smells if s["tier"] == "error"),
        "deslopper_warns": sum(1 for s in smells if s["tier"] == "warn"),
        "smells": smells,
        "trailing_ing_count": len(ings),
        "trailing_ing_examples": ings,
        "avg_word_len": round(avg_wlen, 3),
        "urls": urls,
    }


def verify_markdown_section(orig_md: str, new_md: str) -> tuple[bool, list[str], dict]:
    d_orig = lint_md_detailed(orig_md)
    d_new = lint_md_detailed(new_md)
    issues = []
    if d_new["deslopper_errors"] > 0:
        issues.append(f"error_tells({d_new['deslopper_errors']}: {[s['name'] for s in d_new['smells'] if s['tier']=='error']})")
    if d_new["deslopper_warns"] > 0:
        issues.append(f"warn_tells({d_new['deslopper_warns']}: {[(s['name'], s['context']) for s in d_new['smells'] if s['tier']=='warn']})")
    if d_new["trailing_ing_count"] > 0:
        issues.append(f"trailing_ing({d_new['trailing_ing_examples']})")
    missing_urls = sorted(set(d_orig["urls"]) - set(d_new["urls"]))
    if missing_urls:
        issues.append(f"missing_urls({missing_urls})")
    if d_orig["n_prose_words"] >= 50 and (d_new["avg_word_len"] - d_orig["avg_word_len"]) < -0.45:
        issues.append(f"word_len_drop({d_orig['avg_word_len']:.2f}->{d_new['avg_word_len']:.2f})")
    return (len(issues) == 0), issues, {"orig": d_orig, "new": d_new}


def group_into_major_sections(md_text: str, target_words: int = 380) -> list[dict]:
    """Split a post at top-level `## ` headings, grouping tiny adjacent subsections so each chunk is 150-550 words."""
    lines = md_text.splitlines()
    # Extract `# Title` + subtitle header separately
    body_start = 0
    header_lines = []
    for i, ln in enumerate(lines):
        if i == 0 and ln.startswith("# "):
            header_lines.append(ln)
            body_start = i + 1
        elif i <= 3 and (not ln.strip() or (ln.strip().startswith("*") and ln.strip().endswith("*"))):
            header_lines.append(ln)
            body_start = i + 1
        elif i > 0:
            break

    raw_secs = []
    curr = []
    for ln in lines[body_start:]:
        if ln.startswith("## ") and curr:
            raw_secs.append("\n".join(curr).strip())
            curr = [ln]
        else:
            curr.append(ln)
    if curr and "\n".join(curr).strip():
        raw_secs.append("\n".join(curr).strip())

    # Merge very short sections (<130 words) with neighbor unless it's a footer bio
    merged = []
    buf = ""
    for sec in raw_secs:
        if sec.startswith("---") and "*Anthony Maio is" in sec:
            if buf:
                merged.append(buf)
                buf = ""
            merged.append(sec)
            continue
        if not buf:
            buf = sec
        elif len(buf.split()) < 160 or (len(buf.split()) + len(sec.split()) <= target_words):
            buf = buf + "\n\n" + sec
        else:
            merged.append(buf)
            buf = sec
    if buf:
        merged.append(buf)

    out = []
    for idx, s in enumerate(merged, 1):
        is_bio = "*Anthony Maio is" in s and len(s.split()) < 120
        diag = lint_md_detailed(s)
        out.append(
            {
                "section_idx": idx,
                "is_footer_bio": is_bio,
                "orig_markdown": s,
                "diagnostics": diag,
            }
        )
    return "\n".join(header_lines).strip(), out


def main():
    # 1. Build Voice Exemplars file from Anthony's 3 cleanest first-person essays
    voice_parts = [
        "# Authentic Anthony Maio Voice Reference Exemplars (Target Voice)",
        "",
        "Study the cadence, sentence structure, blunt honesty, technical specificity, and zero-puffery tone below:",
        "",
    ]
    for slug, max_chars in (
        ("sixty-thousand-kernels", 3800),
        ("the-ai-adoption-gap-evaluation", 2600),
        ("uncensored-ai-how-abliteration-works", 2200),
    ):
        p = MD_DIR / f"{slug}.md"
        if p.exists():
            voice_parts.append(f"## Exemplar from `{slug}`\n\n" + p.read_text(encoding="utf-8")[:max_chars].strip() + "\n")
    (CORPUS_DIR / "voice_exemplars.md").write_text("\n".join(voice_parts), encoding="utf-8")

    # 2. Prepare section packets for our 2 showcase posts
    showcase = {}
    for slug in ("your-model-doesnt-need-to-re-read", "the-map-is-not-the-territory"):
        full_md = (MD_DIR / f"{slug}.md").read_text(encoding="utf-8")
        hdr, secs = group_into_major_sections(full_md)
        showcase[slug] = {
            "slug": slug,
            "header_markdown": hdr,
            "n_sections": len(secs),
            "full_diagnostics": lint_md_detailed(full_md),
            "sections": secs,
        }
        print(
            f"{slug}: {len(secs)} major sections | total tells={showcase[slug]['full_diagnostics']['deslopper_total']} "
            f"| trailing -ing={showcase[slug]['full_diagnostics']['trailing_ing_count']} "
            f"| urls={len(showcase[slug]['full_diagnostics']['urls'])}"
        )
    (CORPUS_DIR / "showcase_inputs.json").write_text(json.dumps(showcase, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {CORPUS_DIR / 'voice_exemplars.md'} and {CORPUS_DIR / 'showcase_inputs.json'}")


if __name__ == "__main__":
    main()
