"""Convert cached Substack HTML posts to clean Markdown, run full Markdown deslopper + syntactic forensics,
build the 82-post Slop Leaderboard, and create a strict whole-post Train / Frozen-Eval / Voice-Reference split.

Runs 100% offline inside the sandbox (zero network calls).
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY / "scripts"))
# Also include full jv-k/deslopper Markdown engine for bold-bullet-lead, boldface-overuse, numbered-lead-in, etc.
DESLOPPER_SRC = Path(r"C:\Users\Ant\.gemini\antigravity\brain\3d4b812f-2d4f-4d3d-af38-a717966d055d\scratch\deslopper\src")
if DESLOPPER_SRC.exists():
    sys.path.insert(0, str(DESLOPPER_SRC))

from deslopper.config import resolve as resolve_deslopper
from deslopper.engine import Dialect, _run_tells, scan_prose
from slop_diagnostics import WORD_RE, analyze_passage

CORPUS_DIR = ROOT / "runs/substack-corpus-1227"
MD_DIR = CORPUS_DIR / "markdown"
OUT_DIR = STUDY / "results/substack-pilot-1227"

CFG = resolve_deslopper({"extends": ["deslopper:recommended", "deslopper:aggressive"]})
PRE_TELLS = [t for t in CFG.tells if t.phase == "pre-entity"]
POST_TELLS = [t for t in CFG.tells if t.phase != "pre-entity"]


class SubstackHTMLToMarkdown(HTMLParser):
    """Clean DOM-walk HTML->Markdown converter that strips Substack subscribe/button chrome
    while preserving headings, links, inline code, fenced code blocks, lists, and blockquotes.
    """

    SKIP_CLASSES = {
        "subscription-widget-wrap",
        "subscription-widget",
        "button-wrapper",
        "captioned-button-wrap",
        "share-dialog",
        "post-ufi",
        "footnote-backref",
        "image-link-expand",
    }

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.out: list[str] = []
        self.skip_depth = 0
        self.in_pre = False
        self.in_code = False
        self.list_stack: list[tuple[str, int]] = []
        self.link_stack: list[str | None] = []
        self.in_blockquote = False

    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        ad = dict(attrs)
        cls = set((ad.get("class") or "").split())
        if self.skip_depth > 0:
            if tag not in self.VOID_TAGS:
                self.skip_depth += 1
            return
        if tag in {"script", "style", "svg", "button", "form", "iframe", "figure"} or (cls & self.SKIP_CLASSES):
            if tag not in self.VOID_TAGS:
                self.skip_depth = 1
            return

        if tag in {"h1", "h2", "h3", "h4"}:
            lvl = int(tag[1])
            self.out.append(f"\n\n{'#' * lvl} ")
        elif tag == "p":
            if self.list_stack:
                pass
            elif self.in_blockquote:
                self.out.append("\n> ")
            else:
                self.out.append("\n\n")
        elif tag == "br":
            self.out.append("\n")
        elif tag == "hr":
            self.out.append("\n\n---\n\n")
        elif tag == "blockquote":
            self.in_blockquote = True
            self.out.append("\n\n> ")
        elif tag == "pre":
            self.in_pre = True
            self.out.append("\n\n```\n")
        elif tag == "code":
            if not self.in_pre:
                self.in_code = True
                self.out.append("`")
        elif tag in {"strong", "b"} and not self.in_pre and not self.in_code:
            self.out.append("**")
        elif tag in {"em", "i"} and not self.in_pre and not self.in_code:
            self.out.append("*")
        elif tag == "ul":
            self.list_stack.append(("ul", 0))
            self.out.append("\n")
        elif tag == "ol":
            self.list_stack.append(("ol", 0))
            self.out.append("\n")
        elif tag == "li":
            if self.list_stack:
                kind, idx = self.list_stack[-1]
                idx += 1
                self.list_stack[-1] = (kind, idx)
                indent = "  " * (len(self.list_stack) - 1)
                bullet = f"{idx}. " if kind == "ol" else "- "
                self.out.append(f"\n{indent}{bullet}")
            else:
                self.out.append("\n- ")
        elif tag == "a" and not self.in_pre:
            href = (ad.get("href") or "").strip()
            if href and not href.startswith("#") and "substack.com/subscribe" not in href:
                self.link_stack.append(href)
                self.out.append("[")
            else:
                self.link_stack.append(None)

    def handle_endtag(self, tag: str):
        if self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if tag in {"h1", "h2", "h3", "h4"}:
            self.out.append("\n\n")
        elif tag == "blockquote":
            self.in_blockquote = False
            self.out.append("\n\n")
        elif tag == "pre":
            self.in_pre = False
            self.out.append("\n```\n\n")
        elif tag == "code":
            if not self.in_pre and self.in_code:
                self.in_code = False
                self.out.append("`")
        elif tag in {"strong", "b"} and not self.in_pre and not self.in_code:
            self.out.append("**")
        elif tag in {"em", "i"} and not self.in_pre and not self.in_code:
            self.out.append("*")
        elif tag in {"ul", "ol"}:
            if self.list_stack:
                self.list_stack.pop()
            self.out.append("\n")
        elif tag == "a" and not self.in_pre:
            href = self.link_stack.pop() if self.link_stack else None
            if href:
                self.out.append(f"]({href})")

    def handle_data(self, data: str):
        if self.skip_depth > 0:
            return
        self.out.append(data)

    def handle_entityref(self, name: str):
        if self.skip_depth > 0:
            return
        self.out.append(html.unescape(f"&{name};"))

    def handle_charref(self, name: str):
        if self.skip_depth > 0:
            return
        self.out.append(html.unescape(f"&#{name};"))


def html_to_clean_markdown(raw_html: str) -> str:
    parser = SubstackHTMLToMarkdown()
    parser.feed(raw_html)
    raw_md = "".join(parser.out)
    # Normalize curly quotes / nbsp so `curly-quote` / `nbsp` encoding noise isn't counted as prose slop
    raw_md = (
        raw_md.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u00a0", " ")
    )
    # Clean horizontal whitespace outside fenced code blocks
    cleaned_lines = []
    in_fence = False
    for line in raw_md.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            cleaned_lines.append(line.strip())
            continue
        if in_fence:
            cleaned_lines.append(line.rstrip())
        else:
            # Collapse multiple spaces while preserving list indentation
            m = re.match(r"^(\s*)(.*)$", line)
            indent, rest = m.group(1), " ".join(m.group(2).split())
            # Fix space before punctuation inside bold/links if any
            rest = re.sub(r"\[\s*\](?:\([^)]+\))?", "", rest)
            cleaned_lines.append((indent + rest).rstrip() if rest else "")
    md = "\n".join(cleaned_lines)
    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    return md


def lint_markdown(md_text: str, slug: str) -> dict:
    lines_nl = [ln + "\n" for ln in md_text.splitlines()]
    smells = []
    prose_words = 0
    for pl in scan_prose(lines_nl, Dialect.MARKDOWN):
        prose_words += len(WORD_RE.findall(pl.post_entity))
        smells.extend(_run_tells(PRE_TELLS, pl.pre_entity, slug + ".md", pl.lineno))
        smells.extend(_run_tells(POST_TELLS, pl.post_entity, slug + ".md", pl.lineno))

    smells = [s for s in smells if s.name not in {"curly-quote", "nbsp"}]
    counts = Counter(s.name for s in smells)
    err_cnt = sum(1 for s in smells if s.tier == "error")
    warn_cnt = sum(1 for s in smells if s.tier == "warn")

    # Syntactic & cadence diagnostics across substantive prose paragraphs (>=35 words)
    paras = []
    in_fence = False
    for block in md_text.split("\n\n"):
        b = block.strip()
        if b.startswith("```"):
            continue
        if b.startswith(("#", "-", "*", ">")) or re.match(r"^\d+\.\s", b):
            continue
        # Strip markdown links `[label](url)` -> `label` for pure prose syntactic analysis
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", b)
        plain = plain.replace("**", "").replace("*", "").replace("`", "")
        if len(WORD_RE.findall(plain)) >= 35:
            paras.append(plain)

    p_diags = [analyze_passage(p) for p in paras]
    trailing_ings = sum(d["trailing_ing_count"] for d in p_diags)
    n_p = max(1, len(p_diags))
    mean_wlen = sum(d["avg_word_len"] for d in p_diags) / n_p if p_diags else 0.0
    mean_8ch = sum(d["pct_complex_8ch"] for d in p_diags) / n_p if p_diags else 0.0
    mean_mattr = sum(d["mattr40"] for d in p_diags) / n_p if p_diags else 0.0
    mean_cv = sum(d["rhythm_cv"] for d in p_diags) / n_p if p_diags else 0.0
    mean_odiv = sum(d["opening_diversity"] for d in p_diags) / n_p if p_diags else 0.0

    pw = max(1, prose_words)
    tells_per_1kw = 1000.0 * len(smells) / pw
    ings_per_1kw = 1000.0 * trailing_ings / pw
    # Weighted composite slop index: structural/rhetorical tells + error tells + trailing -ing clauses
    # Discount semicolons slightly relative to unmistakable AI structural tells (bold-bullet-lead, negation-pivot, em-dash, puffery, filler-verb)
    high_signal_tells = sum(
        v for k, v in counts.items() if k not in {"semicolon", "vague-intensifier"}
    )
    composite_slop_per_1kw = 1000.0 * (high_signal_tells * 1.25 + counts["semicolon"] * 0.4 + counts["vague-intensifier"] * 0.4 + trailing_ings * 1.1) / pw

    return {
        "prose_words": prose_words,
        "n_prose_paras": len(paras),
        "total_tells": len(smells),
        "error_tells": err_cnt,
        "warn_tells": warn_cnt,
        "high_signal_tells": high_signal_tells,
        "trailing_ing_clauses": trailing_ings,
        "tells_per_1kw": round(tells_per_1kw, 2),
        "ings_per_1kw": round(ings_per_1kw, 2),
        "composite_slop_score": round(composite_slop_per_1kw, 2),
        "top_tells": counts.most_common(10),
        "tell_counts": dict(counts),
        "avg_word_len": round(mean_wlen, 3),
        "pct_complex_8ch": round(mean_8ch, 2),
        "mattr40": round(mean_mattr, 3),
        "rhythm_cv": round(mean_cv, 3),
        "opening_diversity": round(mean_odiv, 3),
    }


def split_sections(md_text: str) -> list[dict]:
    """Split a Markdown article into ## sections (keeping intro as Section 0) for section-level editing."""
    lines = md_text.splitlines()
    sections = []
    curr_heading = "(Intro)"
    curr_lines = []
    for ln in lines:
        if re.match(r"^#{1,3}\s+\S", ln):
            body = "\n".join(curr_lines).strip()
            if body:
                sections.append({"heading": curr_heading, "body": body})
            curr_heading = ln.strip()
            curr_lines = []
        else:
            curr_lines.append(ln)
    body = "\n".join(curr_lines).strip()
    if body:
        sections.append({"heading": curr_heading, "body": body})
    return sections


def main():
    MD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_posts = [
        json.loads(line)
        for line in (CORPUS_DIR / "raw_posts.jsonl").open(encoding="utf-8")
        if line.strip()
    ]

    records = []
    corpus_tell_totals = Counter()
    for p in raw_posts:
        slug = p["slug"]
        md_body = html_to_clean_markdown(p["body_html"])
        header = f"# {p['title'].strip()}\n"
        if p.get("subtitle"):
            header += f"\n*{p['subtitle'].strip()}*\n"
        full_md = header + "\n" + md_body + "\n"
        (MD_DIR / f"{slug}.md").write_text(full_md, encoding="utf-8")

        metrics = lint_markdown(md_body, slug)
        sections = split_sections(md_body)
        corpus_tell_totals.update(metrics["tell_counts"])
        records.append(
            {
                "slug": slug,
                "url": p["url"],
                "title": p["title"].strip(),
                "subtitle": (p.get("subtitle") or "").strip(),
                "post_date": (p.get("post_date") or "")[:10],
                "wordcount_raw": p.get("wordcount") or 0,
                "n_sections": len(sections),
                "sha256": hashlib.sha256(md_body.encode("utf-8")).hexdigest(),
                **metrics,
            }
        )

    # Filter substantive prose posts (>= 350 prose words) for clean tiering
    substantive = [r for r in records if r["prose_words"] >= 350]
    short_or_media = [r for r in records if r["prose_words"] < 350]

    # Sort descending by composite_slop_score (Worst Offenders first!)
    ranked = sorted(substantive, key=lambda r: r["composite_slop_score"], reverse=True)

    # Assign roles cleanly at the whole-post level:
    # 1. Cleanest 10 substantive posts -> `voice_reference_and_noharm` (authentic Anthony voice exemplars + no-harm eval)
    # 2. Among the remaining high/mid-slop posts:
    #    - Hold out every 5th post across the slop spectrum (including top-tier worst offenders!) as `frozen_eval` (12 posts)
    #      so future "Before vs After Gadsby" showcases include strictly held-out worst offenders!
    #    - Note: keep `the-map-is-not-the-territory` as `taste_lock_pilot` (never leaked into frozen_eval).
    cleanest_slugs = {r["slug"] for r in ranked[-10:]}
    slop_candidates = [r for r in ranked if r["slug"] not in cleanest_slugs]

    frozen_eval_slugs = set()
    for idx, r in enumerate(slop_candidates):
        if r["slug"] == "the-map-is-not-the-territory":
            continue
        if len(frozen_eval_slugs) < 12 and idx % 4 == 1:
            frozen_eval_slugs.add(r["slug"])

    for r in records:
        if r["prose_words"] < 350:
            r["split"] = "short_or_media_skip"
        elif r["slug"] == "the-map-is-not-the-territory":
            r["split"] = "taste_lock_showcase"
        elif r["slug"] in cleanest_slugs:
            r["split"] = "voice_reference_clean"
        elif r["slug"] in frozen_eval_slugs:
            r["split"] = "frozen_eval_holdout"
        else:
            r["split"] = "train_rewrite_pool"

    ranked_all = sorted(records, key=lambda r: r["composite_slop_score"], reverse=True)

    summary = {
        "total_posts": len(records),
        "substantive_posts": len(substantive),
        "total_prose_words": sum(r["prose_words"] for r in records),
        "total_deslopper_tells": sum(r["total_tells"] for r in records),
        "total_trailing_ing_clauses": sum(r["trailing_ing_clauses"] for r in records),
        "split_counts": dict(Counter(r["split"] for r in records)),
        "corpus_top_tells": corpus_tell_totals.most_common(25),
        "top15_worst_offenders": ranked[:15],
        "top10_cleanest_voice_exemplars": list(reversed(ranked[-10:])),
        "all_posts_ranked": ranked_all,
    }
    (OUT_DIR / "leaderboard.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write clean Markdown LEADERBOARD.md
    md = [
        "# `anthonymaio.substack.com` — 82-Post Slop Forensics & Leaderboard",
        "",
        f"- **Posts analyzed:** `{summary['total_posts']}` (`{summary['substantive_posts']}` substantive prose essays `>=350` words; **`{summary['total_prose_words']:,}`** prose words excluding code blocks)",
        f"- **Total deterministic `deslopper` tells found:** **`{summary['total_deslopper_tells']:,}`** + **`{summary['total_trailing_ing_clauses']:,}`** trailing `-ing` participial tack-ons",
        f"- **Whole-post splits:** `{summary['split_counts']}`",
        "",
        "## 1. Corpus-Wide Top Slop Tells Across All 82 Posts",
        "",
        "| Rank | Tell (`jv-k/deslopper`) | Total Hits Across Archive |",
        "|---:|---|---:|",
    ]
    for idx, (tname, cnt) in enumerate(summary["corpus_top_tells"][:18], 1):
        md.append(f"| {idx} | `{tname}` | **{cnt}** |")

    md.extend([
        "",
        "## 2. Top 15 Worst Slop Offenders (Prime Candidates for Before/After Repair)",
        "",
        "| Rank | Date | Title | Prose Words | Tells (`err`/`warn`) | Trailing `-ing` | **Slop Score / 1kw** | Split | Top Tells |",
        "|---:|---|---|---:|---:|---:|---:|---|---|",
    ])
    for idx, r in enumerate(summary["top15_worst_offenders"], 1):
        tt = ", ".join(f"`{k}`({v})" for k, v in r["top_tells"][:4])
        md.append(
            f"| {idx} | {r['post_date']} | [{r['title']}]({r['url']}) | {r['prose_words']:,} | "
            f"**{r['total_tells']}** ({r['error_tells']}/{r['warn_tells']}) | **{r['trailing_ing_clauses']}** | "
            f"**{r['composite_slop_score']}** | `{r['split']}` | {tt} |"
        )

    md.extend([
        "",
        "## 3. Top 10 Cleanest Authentic Voice Posts (Target Voice Reference Tier)",
        "",
        "| Rank | Date | Title | Prose Words | Tells | Trailing `-ing` | **Slop Score / 1kw** | WordLen / `>=8ch%` |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for idx, r in enumerate(summary["top10_cleanest_voice_exemplars"], 1):
        md.append(
            f"| {idx} | {r['post_date']} | [{r['title']}]({r['url']}) | {r['prose_words']:,} | "
            f"{r['total_tells']} | {r['trailing_ing_clauses']} | **{r['composite_slop_score']}** | "
            f"{r['avg_word_len']} / {r['pct_complex_8ch']}% |"
        )

    (OUT_DIR / "LEADERBOARD.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Analyzed {len(records)} posts ({summary['total_prose_words']:,} prose words). Wrote {OUT_DIR / 'LEADERBOARD.md'}")
    print("Top 8 Worst Offenders:")
    for i, r in enumerate(summary["top15_worst_offenders"][:8], 1):
        print(f"  {i}. [{r['post_date']}] score={r['composite_slop_score']:5.2f} ({r['total_tells']} tells, {r['trailing_ing_clauses']} -ing, {r['prose_words']}w, {r['split']}) {r['title']}")
    print("Top 5 Cleanest Voice Exemplars:")
    for i, r in enumerate(summary["top10_cleanest_voice_exemplars"][:5], 1):
        print(f"  {i}. [{r['post_date']}] score={r['composite_slop_score']:5.2f} ({r['total_tells']} tells, {r['trailing_ing_clauses']} -ing, {r['prose_words']}w) {r['title']}")


if __name__ == "__main__":
    main()
