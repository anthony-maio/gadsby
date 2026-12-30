"""Gadsby-Gemma4 v1.1 Markdown Linter, Dual-Adapter Deslopper & Batch Repair Engine.

Provides two CLI entrypoints wired into `gadsby`:
  - `gadsby lint <file_or_dir> [--recursive] [--fail-on-slop] [--json PATH] [--top N]`
      Fast (<100ms CPU) Markdown slop audit combining 55 MIT `deslopper` rules (`recommended` + `aggressive`),
      Kasa et al. trailing `-ing` participial tack-ons, ASCII `--` dashes, and structural template/bullet-wall flags.
  - `gadsby deslop <file_or_dir> [-o OUT] [--mode auto|aggressive|surgical] [--backend cuda|ollama|openai-compat]`
      Full-document Markdown prose editor powered by `google/gemma-4-E4B-it` + dual Rank-16 LoRA adapters
      (`adapter_sft` + `adapter_dpo`), lossless URL/code/table/image masking, structure-aware paragraph routing,
      strict accept-or-keep-original gating, and paragraph-window bidirectional `DeBERTa-v3` NLI validation.
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path

from cli._deslopper.config import resolve as resolve_deslopper
from cli._deslopper.engine import Dialect, _run_tells, scan_prose

DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEFAULT_NLI_REV = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"

SYSTEM_INSTRUCTION = (
    "You are Gadsby, a high-craft technical and literary prose editor. "
    "Rewrite the provided Markdown draft in the requested mode (`aggressive` or `surgical`) "
    "to eliminate all AI slop clichés, decorative em-dashes and semicolons, slide-deck bold-bullet "
    "lists, negation-pivot slogans, and trailing -ing participial tack-ons. "
    "Write in a direct, skeptical, grounded adult practitioner voice with natural sentence-length "
    "variation. Preserve 100% of factual claims, numbers, epistemic hedges, code blocks, and "
    "Markdown link URLs, and never dumb down vocabulary. Output ONLY the revised Markdown."
)

_CFG = resolve_deslopper({"extends": ["deslopper:recommended", "deslopper:aggressive"]})
_PRE_TELLS = [t for t in _CFG.tells if t.phase == "pre-entity"]
_POST_TELLS = [t for t in _CFG.tells if t.phase != "pre-entity"]

WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['’-][A-Za-zÀ-ÖØ-öø-ÿ]+)*")
LINK_URL_RE = re.compile(r"\[[^\]]+\]\(((?:https?://|mailto:)[^\s()]+(?:\([^\s()]*\)[^\s()]*)*)\)")
BARE_URL_RE = re.compile(r"(?<!\]\()(?<!\S)(<?)((?:https?://|mailto:)[^\s<>]+?)(>?)(?=[.,;:!?)]*(?:\s|$))")
REF_LINK_DEF_RE = re.compile(r"^[ ]{0,3}\[([^\]]+)\]:[ \t]*(\S+)(?:[ \t]+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?[ \t]*$")
REF_LINK_USE_RE = re.compile(r"(?<!!)\[([^\]]+)\]\[([^\]]*)\]")

TRAILING_ING_RE = re.compile(
    r",\s+([a-z]{3,}ing\b[^.!?\n;—–]{6,95})(?=[.!?\n;]|$)",
    re.IGNORECASE,
)
NON_PARTICIPLE_ING = {
    "according",
    "assuming",
    "barring",
    "concerning",
    "considering",
    "depending",
    "during",
    "everything",
    "following",
    "including",
    "nothing",
    "notwithstanding",
    "pending",
    "regarding",
    "something",
    "anything",
    "morning",
    "evening",
    "spring",
    "string",
    "thing",
    "things",
    "ceiling",
    "feeling",
    "building",
    "buildings",
    "meaning",
    "wedding",
    "king",
    "ring",
    "wing",
    "bring",
}

TEMPLATE_MARKERS = (
    "**Detail:**",
    "**ELI5:**",
    "**Research Impact:**",
    "**Product Impact:**",
    "**Key Takeaway:**",
    "**Why it matters:**",
    "**The bottom line:**",
)
BOLD_BULLET_RE = re.compile(r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s+\*\*[^*\n]{2,90}\*\*")
STRUCT_CALLOUT_PREFIX_RE = re.compile(r"^((?:[-*]|\d+[.)])?\s*\*\*([^*\n]{1,55}:)\*\*\s+)([\s\S]+)$")
SOURCE_BAR_RE = re.compile(r"^\s*(?:\*\*Sources?:\*\*|Sources?:)\s+\[", re.IGNORECASE)
ASCII_EMDASH_RE = re.compile(r"(?<!-)\s--\s(?!-)")
FRONTMATTER_RE = re.compile(r"\A(---\r?\n[\s\S]*?\r?\n---(?:\r?\n)+)")
STANDALONE_IMAGE_RE = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$")
HTML_EMBED_BLOCK_RE = re.compile(r"^\s*<(?:figure|iframe|video|audio|table|svg)\b[\s\S]*$", re.IGNORECASE)
OPEN_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)$")

NUM_ANCHOR_RE = re.compile(r"\b(?:\d{2,}(?:[.,:/-]\d+)*%?|\d+[.,]\d+%?|\d+%|\$\d+(?:[.,]\d+)*)\b")
TECH_ID_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9-]*\d[A-Za-z0-9.-]*|[A-Z]{3,8})\b")
IGNORE_ACRONYMS = {"ELI", "ELI5", "URL", "URLS", "THE", "AND", "FOR", "NOT", "ALL", "BUT", "ARE", "YOU", "WHY", "HOW"}


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def _safe_json_for_html_script(obj) -> str:
    """Serialize JSON safely for inline `<script>` embedding (prevents `</script>` / `<!--` injection)."""
    raw = json.dumps(obj, ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def mask_fenced_code_blocks(md: str, block_map: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """CommonMark-aware fenced code block masker supporting nested fences (e.g. ```` wrapping ```)."""
    bmap: dict[str, str] = {} if block_map is None else dict(block_map)
    lines = md.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        ln_no_nl = lines[i].rstrip("\r\n")
        m = OPEN_FENCE_RE.match(ln_no_nl)
        if m:
            fence = m.group(1)
            info = m.group(2)
            # CommonMark: backtick info strings cannot contain backticks
            if fence[0] == "`" and "`" in info:
                out.append(lines[i])
                i += 1
                continue
            fchar, flen = fence[0], len(fence)
            close_re = re.compile(rf"^ {{0,3}}{re.escape(fchar)}{{{flen},}}[ \t]*$")
            block_lines = [lines[i]]
            j = i + 1
            while j < n:
                block_lines.append(lines[j])
                if close_re.match(lines[j].rstrip("\r\n")):
                    j += 1
                    break
                j += 1
            raw_block = "".join(block_lines)
            trailing_nl = ""
            if raw_block.endswith("\r\n"):
                trailing_nl = "\r\n"
                raw_block = raw_block[:-2]
            elif raw_block.endswith("\n"):
                trailing_nl = "\n"
                raw_block = raw_block[:-1]
            tok = f"[[CODE_BLOCK_{len(bmap) + 1}]]"
            bmap[tok] = raw_block
            out.append(tok + trailing_nl)
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "".join(out), bmap


def strip_fenced_code_blocks(md: str) -> str:
    masked, bmap = mask_fenced_code_blocks(md)
    for tok in bmap:
        masked = masked.replace(tok, "")
    return masked


def _iter_inline_links(text: str):
    """Yield `(start, end, is_image, label, target_raw, title_part)` for Markdown inline links/images.

    Handles balanced parentheses inside URLs (e.g. Wikipedia `Foo_(bar)`), optional titles
    (`[text](url "title")`), angle-bracket targets (`[text](<url>)`), and relative links.
    """
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        is_img = ch == "!" and i + 1 < n and text[i + 1] == "["
        if not (ch == "[" or is_img):
            i += 1
            continue
        start = i
        lb_start = i + 2 if is_img else i + 1
        # Scan matching ']' (not crossing double newline)
        j = lb_start
        depth = 1
        while j < n and depth > 0:
            if text[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if text[j] == "\n" and j + 1 < n and text[j + 1] == "\n":
                break
            if text[j] == "[":
                depth += 1
            elif text[j] == "]":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0 or j + 1 >= n or text[j + 1] != "(":
            i += 1
            continue
        label = text[lb_start:j]
        p_start = j + 2
        k = p_start
        # Optional leading whitespace
        while k < n and text[k] in " \t":
            k += 1
        if k >= n:
            i += 1
            continue
        # Parse target (either `<...>` or balanced-parens non-whitespace)
        if text[k] == "<":
            t_start = k
            k += 1
            while k < n and text[k] not in ">\n":
                if text[k] == "\\" and k + 1 < n:
                    k += 2
                    continue
                k += 1
            if k >= n or text[k] != ">":
                i += 1
                continue
            k += 1
            target_raw = text[t_start:k]
        else:
            t_start = k
            p_depth = 0
            while k < n and text[k] not in " \t\r\n":
                if text[k] == "\\" and k + 1 < n:
                    k += 2
                    continue
                if text[k] == "(":
                    p_depth += 1
                elif text[k] == ")":
                    if p_depth == 0:
                        break
                    p_depth -= 1
                k += 1
            target_raw = text[t_start:k]
        if not target_raw:
            i += 1
            continue
        # Parse optional title until closing ')'
        title_start = k
        while k < n and text[k] in " \t":
            k += 1
        if k < n and text[k] in ('"', "'", "("):
            q = ")" if text[k] == "(" else text[k]
            k += 1
            while k < n and text[k] != q and text[k] != "\n":
                if text[k] == "\\" and k + 1 < n:
                    k += 2
                    continue
                k += 1
            if k >= n or text[k] != q:
                i += 1
                continue
            k += 1
            while k < n and text[k] in " \t":
                k += 1
        if k >= n or text[k] != ")":
            i += 1
            continue
        title_part = text[title_start:k]
        yield (start, k + 1, is_img, label, target_raw, title_part)
        i = k + 1


def extract_all_links(md: str) -> list[str]:
    """Extract all protected link targets (inline external/relative/titled, reference defs/usages, bare URLs)."""
    no_code = strip_fenced_code_blocks(md)
    targets: set[str] = set()
    covered: list[tuple[int, int]] = []
    for st, en, is_img, _lbl, tgt, _title in _iter_inline_links(no_code):
        covered.append((st, en))
        if not is_img:
            targets.add(tgt.strip("<>"))

    # Reference link definitions & usages
    for ln in no_code.splitlines():
        rm = REF_LINK_DEF_RE.match(ln)
        if rm:
            targets.add(rm.group(2).strip("<>"))
    for rm in REF_LINK_USE_RE.finditer(no_code):
        ref_id = (rm.group(2) or rm.group(1)).strip().lower()
        if ref_id:
            targets.add(f"ref:{ref_id}")

    # Bare URLs outside inline links and reference definitions
    for bm in BARE_URL_RE.finditer(no_code):
        if any(st <= bm.start() < en for st, en in covered):
            continue
        line_start = no_code.rfind("\n", 0, bm.start()) + 1
        line_end = no_code.find("\n", bm.end())
        line_str = no_code[line_start : (len(no_code) if line_end == -1 else line_end)]
        if REF_LINK_DEF_RE.match(line_str):
            continue
        targets.add(bm.group(2))

    return sorted(targets)


def word_edit_pct(a: str, b: str) -> float:
    wa, wb = a.split(), b.split()
    if not wa:
        return 0.0
    prev = list(range(len(wb) + 1))
    for i, x in enumerate(wa, 1):
        curr = [i] + [0] * len(wb)
        for j, y in enumerate(wb, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if x == y else 1))
        prev = curr
    return round(100.0 * prev[-1] / len(wa), 1)


def find_trailing_ings(prose_text: str) -> list[str]:
    hits = []
    for m in TRAILING_ING_RE.finditer(prose_text):
        phrase = m.group(1).strip()
        first_word = phrase.split()[0].lower().rstrip(",.:;")
        if first_word not in NON_PARTICIPLE_ING:
            hits.append(", " + phrase)
    return hits


def has_structural_template(md: str) -> bool:
    return any(tag in md for tag in TEMPLATE_MARKERS)


def has_bold_bullet_wall(md: str) -> bool:
    return len(BOLD_BULLET_RE.findall(md)) >= 2


def count_ascii_emdashes(md: str) -> int:
    no_code = strip_fenced_code_blocks(md)
    return len(ASCII_EMDASH_RE.findall(no_code))


def lint_markdown(md_text: str) -> dict:
    """Deterministic Markdown prose diagnostic (<10ms per section on CPU)."""
    lines = md_text.splitlines()
    smells = []
    prose_lines = []
    for pl in scan_prose([ln + "\n" for ln in lines], Dialect.MARKDOWN):
        prose_lines.append(pl.post_entity)
        for s in list(_run_tells(_PRE_TELLS, pl.pre_entity, "doc.md", pl.lineno)) + list(
            _run_tells(_POST_TELLS, pl.post_entity, "doc.md", pl.lineno)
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

    prose_joined = "\n".join(ln.strip() for ln in prose_lines if ln.strip() and not ln.lstrip().startswith("#"))
    ing_hits = []
    for para in prose_joined.split("\n"):
        if len(para.split()) >= 12:
            ing_hits.extend(find_trailing_ings(para))

    words = WORD_RE.findall(prose_joined)
    n_words = len(words)
    avg_wlen = round(sum(len(w) for w in words) / max(1, n_words), 3)
    urls = extract_all_links(md_text)
    errs = sum(1 for s in smells if s["tier"] == "error")
    warns = sum(1 for s in smells if s["tier"] != "error")
    ascii_dashes = count_ascii_emdashes(md_text)
    slop_per_1kw = round(1000.0 * (len(smells) + len(ing_hits)) / max(1, n_words), 2)

    return {
        "n_prose_words": n_words,
        "deslopper_total": len(smells),
        "deslopper_errors": errs,
        "deslopper_warns": warns,
        "smells": smells,
        "trailing_ing_count": len(ing_hits),
        "trailing_ing_examples": ing_hits[:10],
        "ascii_emdashes": ascii_dashes,
        "has_template": has_structural_template(md_text),
        "has_bold_bullets": has_bold_bullet_wall(md_text),
        "slop_per_1kw": slop_per_1kw,
        "avg_word_len": avg_wlen,
        "urls": urls,
    }


def verify_section_rewrite(orig_md: str, new_md: str) -> tuple[bool, list[str], dict]:
    d_orig = lint_markdown(orig_md)
    d_new = lint_markdown(new_md)
    issues = []
    if not new_md.strip():
        issues.append("empty_output")
    if d_new["deslopper_errors"] > 0:
        issues.append(f"error_tells({d_new['deslopper_errors']})")
    if d_new["deslopper_warns"] > 0:
        issues.append(f"warn_tells({d_new['deslopper_warns']})")
    if d_new["trailing_ing_count"] > 0:
        issues.append(f"trailing_ing({d_new['trailing_ing_count']})")
    missing_urls = sorted(set(d_orig["urls"]) - set(d_new["urls"]))
    if missing_urls:
        issues.append(f"missing_urls({missing_urls})")
    if d_orig["n_prose_words"] >= 60 and d_new["avg_word_len"] < min(5.15, d_orig["avg_word_len"] - 0.50):
        issues.append(f"register_drop({d_orig['avg_word_len']}->{d_new['avg_word_len']})")
    if d_orig["n_prose_words"] >= 40 and d_new["n_prose_words"] < d_orig["n_prose_words"] * 0.35:
        issues.append(f"over_truncated({d_orig['n_prose_words']}->{d_new['n_prose_words']})")
    return len(issues) == 0, issues, {"orig": d_orig, "new": d_new}


def _is_markdown_table_block(block: str) -> bool:
    lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    return all("|" in ln for ln in lines[:2]) and bool(re.match(r"^\|?[\s:-]+\|[\s|:-]*$", lines[1]))


def _is_ref_def_block(block: str) -> bool:
    lines = [ln for ln in block.splitlines() if ln.strip()]
    return bool(lines) and all(REF_LINK_DEF_RE.match(ln) for ln in lines)


def _is_indented_code_block(block: str) -> bool:
    lines = [ln for ln in block.splitlines() if ln.strip()]
    if not lines:
        return False
    return all(ln.startswith(("    ", "\t")) for ln in lines)


def _is_blockquote_block(block: str) -> bool:
    lines = [ln.lstrip() for ln in block.splitlines() if ln.strip()]
    return bool(lines) and all(ln.startswith(">") for ln in lines)


def mask_markdown_full(md: str) -> tuple[str, dict[str, str], dict[str, str]]:
    """Losslessly masks nested fenced code blocks, tables/images/HTML/ref-defs/blockquotes, and all inline/bare URLs."""
    t, block_map = mask_fenced_code_blocks(md)
    url_to_tok: dict[str, str] = {}
    tok_to_url: dict[str, str] = {}

    # Mask standalone image blocks, Markdown tables, raw HTML embed blocks, reference-link definition blocks,
    # pure 4-space indented code blocks, and Markdown blockquotes (`> ...`) so quoted specimens survive verbatim
    out_paras = []
    for para in re.split(r"(\n{2,})", t):
        if not para or para.startswith("\n"):
            out_paras.append(para)
            continue
        stripped = para.strip()
        if (
            STANDALONE_IMAGE_RE.match(stripped)
            or _is_markdown_table_block(stripped)
            or HTML_EMBED_BLOCK_RE.match(stripped)
            or _is_ref_def_block(para)
            or _is_indented_code_block(para)
            or _is_blockquote_block(para)
        ):
            atok = f"[[ASSET_BLOCK_{len(block_map) + 1}]]"
            block_map[atok] = para
            out_paras.append(atok)
        else:
            out_paras.append(para)
    t = "".join(out_paras)

    def _tok_for(raw_target: str) -> str:
        if raw_target not in url_to_tok:
            utok = f"https://u.gadsby/{len(url_to_tok) + 1}"
            url_to_tok[raw_target] = utok
            tok_to_url[utok] = raw_target
        return url_to_tok[raw_target]

    # Mask all inline links (preserving optional title and balanced parens in target)
    rebuilt: list[str] = []
    last = 0
    for st, en, is_img, lbl, tgt, title_part in _iter_inline_links(t):
        rebuilt.append(t[last:st])
        if is_img:
            rebuilt.append(t[st:en])
        else:
            utok = _tok_for(tgt + title_part)
            rebuilt.append(f"[{lbl}]({utok})")
        last = en
    rebuilt.append(t[last:])
    t = "".join(rebuilt)

    # Mask bare URLs outside already-masked links
    def _sub_bare(m: re.Match) -> str:
        lt, url, gt = m.group(1), m.group(2), m.group(3)
        if url.startswith("https://u.gadsby/"):
            return m.group(0)
        return f"{lt}{_tok_for(url)}{gt}"

    t = BARE_URL_RE.sub(_sub_bare, t)
    return t, tok_to_url, block_map


def unmask_markdown_full(md: str, tok_to_url: dict[str, str], block_map: dict[str, str]) -> str:
    t = md
    for utok in sorted(tok_to_url.keys(), key=len, reverse=True):
        t = t.replace(utok, tok_to_url[utok])
    for btok in sorted(block_map.keys(), key=len, reverse=True):
        t = t.replace(btok, block_map[btok])
    return t


def reattach_verbatim_anchor_links(orig_md: str, cand_md: str) -> str:
    orig_links = [
        (lbl, tgt + title_part)
        for _st, _en, is_img, lbl, tgt, title_part in _iter_inline_links(strip_fenced_code_blocks(orig_md))
        if not is_img and len(lbl) >= 10
    ]
    present_targets = set(extract_all_links(cand_md))
    out = cand_md
    for anchor, target_full in orig_links:
        clean_target = target_full.split()[0].strip("<>")
        if clean_target in present_targets:
            continue
        clean_anch = anchor.strip("*_ ")
        if len(clean_anch) < 10:
            continue
        pat = re.compile(r"(?<!\[)" + re.escape(clean_anch) + r"(?!\])")
        if len(pat.findall(out)) == 1:
            out = pat.sub(f"[{clean_anch}]({target_full})", out, count=1)
            present_targets.add(clean_target)
    return out


def split_document_sections(doc_md: str) -> tuple[str, list[dict]]:
    """Splits a full Markdown article into leading YAML frontmatter + ordered sections without corrupting code indentation."""
    frontmatter = ""
    body = doc_md
    fm = FRONTMATTER_RE.match(doc_md)
    if fm:
        frontmatter = fm.group(1)
        body = doc_md[len(frontmatter) :]

    # Mask fenced code blocks FIRST so nested fences and indented Python/code blocks are never split or stripped
    masked_body, code_map = mask_fenced_code_blocks(body)

    # Split along H2 headings (`## `) on the fence-masked body
    lines = masked_body.splitlines()
    sections_lines: list[list[str]] = []
    cur: list[str] = []
    for ln in lines:
        if ln.startswith("## ") and cur:
            sections_lines.append(cur)
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        sections_lines.append(cur)

    segments: list[dict] = []
    for idx, slines in enumerate(sections_lines):
        # Strip only leading/trailing blank lines, NEVER leading spaces on indented lines!
        while slines and not slines[0].strip():
            slines = slines[1:]
        while slines and not slines[-1].strip():
            slines = slines[:-1]
        if not slines:
            continue
        raw_masked_sec = "\n".join(slines)

        # Preserve pure H1 header/byline block at top of article if it has no body paragraph >= 28 words
        if idx == 0 and raw_masked_sec.startswith("# "):
            paras = [p for p in re.split(r"\n{2,}", raw_masked_sec) if p.strip()]
            body_paras = [p for p in paras if not p.lstrip().startswith("#") and p.strip() != "---" and len(p.split()) >= 28]
            if not body_paras:
                segments.append({"kind": "header_passthrough", "markdown": unmask_markdown_full(raw_masked_sec, {}, code_map)})
                continue
            hdr_parts = []
            rest_idx = 0
            for p_i, p in enumerate(paras):
                ps = p.strip()
                if ps.startswith("# ") or ps == "---" or (p_i <= 2 and len(ps.split()) < 22):
                    hdr_parts.append(p)
                    rest_idx = p_i + 1
                else:
                    break
            if hdr_parts and rest_idx < len(paras):
                segments.append(
                    {"kind": "header_passthrough", "markdown": unmask_markdown_full("\n\n".join(hdr_parts), {}, code_map)}
                )
                raw_masked_sec = "\n\n".join(paras[rest_idx:])

        # Sub-split very long non-template sections (>680 prose words) while fenced code blocks remain masked
        if len(raw_masked_sec.split()) > 680 and not has_structural_template(raw_masked_sec):
            for chunk in split_cohesive_chunks(raw_masked_sec, target_max_words=360):
                segments.append({"kind": "section", "markdown": unmask_markdown_full(chunk, {}, code_map)})
        else:
            segments.append({"kind": "section", "markdown": unmask_markdown_full(raw_masked_sec, {}, code_map)})
    return frontmatter, segments


def classify_section_route(masked_md: str, requested_mode: str = "auto") -> dict:
    diag = lint_markdown(masked_md)
    w = max(1, len(masked_md.split()))
    tmpl = diag["has_template"]
    bbul = diag["has_bold_bullets"]
    ascii_dashes = diag["ascii_emdashes"]
    tells = diag["deslopper_total"]
    errs = diag["deslopper_errors"]
    ings = diag["trailing_ing_count"]
    rate = 1000.0 * (tells + ings) / w

    if requested_mode == "surgical":
        is_clean = tells == 0 and ings == 0 and ascii_dashes == 0
    else:
        is_clean = tells == 0 and ings == 0 and not tmpl and not bbul and ascii_dashes == 0
    if requested_mode == "aggressive":
        # Honor explicit --mode aggressive on dirty sections or clean sections with >=20 prose words
        route = "structural_aggressive" if (not is_clean or diag["n_prose_words"] >= 20) else "passthrough"
    elif is_clean:
        route = "passthrough"
    elif requested_mode == "surgical":
        route = "surgical_paragraph"
    elif tmpl or bbul or errs >= 2 or rate >= 18.0:
        route = "structural_aggressive"
    else:
        route = "cohesive_surgical"

    return {
        "route": route,
        "words": w,
        "tells": tells,
        "errors": errs,
        "trailing_ing": ings,
        "ascii_emdashes": ascii_dashes,
        "rate_per_1kw": round(rate, 1),
        "diag": diag,
    }


def split_cohesive_chunks(masked_md: str, target_max_words: int = 230) -> list[str]:
    """Splits a masked section into ~target_max_words paragraph groups without stripping leading indentation."""
    raw_blocks = [b for b in re.split(r"\n{2,}", masked_md) if b.strip()]
    if len(raw_blocks) <= 2 or len(masked_md.split()) <= target_max_words + 40:
        return [masked_md]

    merged_blocks: list[str] = []
    carry = ""
    for b in raw_blocks:
        bs = b.strip()
        is_hdr = (
            bs.startswith("#")
            or bs == "---"
            or bs.startswith("[[ASSET_BLOCK_")
            or bs.startswith("[[CODE_BLOCK_")
            or (len(bs.split()) <= 8 and not bs.endswith((".", "!", "?")))
        )
        if is_hdr:
            carry = (carry + "\n\n" + b) if carry else b
        else:
            merged_blocks.append((carry + "\n\n" + b) if carry else b)
            carry = ""
    if carry:
        if merged_blocks:
            merged_blocks[-1] = merged_blocks[-1] + "\n\n" + carry
        else:
            merged_blocks.append(carry)

    chunks: list[str] = []
    cur: list[str] = []
    cur_w = 0
    for b in merged_blocks:
        bw = len(b.split())
        if cur and (cur_w + bw > target_max_words):
            chunks.append("\n\n".join(cur))
            cur = [b]
            cur_w = bw
        else:
            cur.append(b)
            cur_w += bw
    if cur:
        if chunks and cur_w < 55 and (len(chunks[-1].split()) + cur_w <= 310):
            chunks[-1] = chunks[-1] + "\n\n" + "\n\n".join(cur)
        else:
            chunks.append("\n\n".join(cur))
    return chunks


def build_gadsby_prompt(masked_md: str, mode: str) -> str:
    diag = lint_markdown(masked_md)
    smells = [f"{s['name']}({s['context'].strip()!r})" for s in diag["smells"][:14]]
    ings = [repr(x[:50]) for x in diag["trailing_ing_examples"][:6]]
    urls = diag["urls"]
    lines = [
        SYSTEM_INSTRUCTION,
        "",
        f"Mode: {mode}",
        f"Protected URLs ({len(urls)}): {', '.join(urls) if urls else 'none'}",
        f"Flagged Deslopper Tells ({diag['deslopper_total']}): {'; '.join(smells) if smells else 'none'}",
        f"Flagged Trailing -ing Clauses ({diag['trailing_ing_count']}): {'; '.join(ings) if ings else 'none'}",
    ]
    if diag["ascii_emdashes"] > 0:
        lines.append(f"Flagged ASCII Double-Hyphen Dashes (` -- ` to replace with clean punctuation): {diag['ascii_emdashes']}")
    if mode == "surgical":
        lines.append(
            "Surgical Constraint: Fix ONLY the flagged tell(s) or trailing -ing clause(s) in this passage. "
            "Preserve every sentence, factual claim, number, epistemic hedge, link, and dry joke without dropping clauses."
        )
    lines.extend(["", "Draft Markdown:", masked_md.strip()])
    return "\n".join(lines)


def split_surgical_callout_prefix(block_md: str) -> tuple[str, str, str]:
    """Detaches a leading bold structural label like `**Detail:** ` so surgical edits preserve format labels verbatim."""
    m = STRUCT_CALLOUT_PREFIX_RE.match(block_md.strip())
    if not m or "\n" in m.group(3).strip():
        return "", "", block_md.strip()
    return m.group(1), m.group(2), m.group(3).strip()


def reattach_surgical_callout_prefix(prefix: str, label_colon: str, rewritten_body: str) -> str:
    body = rewritten_body.strip()
    if not body:
        return ""
    if not prefix:
        return body
    lbl = re.escape(label_colon.rstrip(":"))
    body = re.sub(rf"^(?:[-*]|\d+[.)])?\s*(?:\*\*)?{lbl}\s*:(?:\*\*)?\s*", "", body, flags=re.IGNORECASE).strip()
    return prefix + body if body else ""


def normalize_source_citation_bar(block_md: str) -> str | None:
    """Deterministically replaces middle-dot separators (` · `) in `**Source:** [A](...) · [B](...)` bars without an LLM call."""
    if SOURCE_BAR_RE.match(block_md) and "·" in block_md and "\n" not in block_md.strip():
        cleaned = re.sub(r"\s*·\s*", ", ", block_md.strip())
        d = lint_markdown(cleaned)
        if d["deslopper_total"] == 0 and d["trailing_ing_count"] == 0:
            return cleaned
    return None


def strip_md_to_plain_paras(md: str, drop_redundant_eli5: bool = False) -> list[str]:
    no_code = strip_fenced_code_blocks(md)
    paras = []
    has_detail = "**Detail:**" in md or "**Detail**:" in md
    for b in re.split(r"\n{2,}", no_code.strip()):
        b = b.strip()
        if not b or b == "---" or b.startswith("#") or b.startswith("[[ASSET_BLOCK_"):
            continue
        b_clean_lead = b.lstrip("*_ ")
        if drop_redundant_eli5 and has_detail and b_clean_lead.startswith("ELI5:"):
            continue
        if b_clean_lead.startswith(("Source:", "Sources:", "Image credit:", "Release |", "Research |")) and len(b.split()) <= 22:
            continue
        p = re.sub(r"\(\s*\[[^\]]+\]\([^)]+\)(?:\s*[;,]\s*\[[^\]]+\]\([^)]+\))*\s*\)", "", b)
        p = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", p)
        p = re.sub(r"^#{1,6}\s+", "", p, flags=re.MULTILINE)
        p = p.replace("***", "").replace("**", "").replace("*", "").replace("`", "")
        p = re.sub(r"^(?:Detail|ELI5|Research Impact|Product Impact)\s*:\s*", "", p, flags=re.IGNORECASE)
        p = " ".join(p.split())
        if len(p.split()) >= 11:
            paras.append(p)
    return paras


def anchor_recall_score(orig_md: str, cand_md: str) -> dict:
    joined = "\n".join(strip_md_to_plain_paras(orig_md, drop_redundant_eli5=True))
    orig_nums = {n.lstrip("$") for n in NUM_ANCHOR_RE.findall(joined)}
    orig_techs = {t for t in TECH_ID_RE.findall(joined) if t.upper() not in IGNORE_ACRONYMS}
    cand_low = "\n".join(strip_md_to_plain_paras(cand_md, drop_redundant_eli5=False)).lower()
    kept_nums = sum(1 for n in orig_nums if n.lower() in cand_low or n.replace(",", "") in cand_low.replace(",", ""))
    kept_techs = sum(1 for t in orig_techs if t.lower() in cand_low)
    tot = len(orig_nums) + len(orig_techs)
    return {"anchor_recall": round(1.0 if tot == 0 else (kept_nums + kept_techs) / tot, 4), "total_anchors": tot}


def looks_truncated(md_text: str) -> bool:
    s = md_text.strip()
    if not s:
        return True
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    while lines and (lines[-1] in ("---", "***", "___") or lines[-1].startswith("[[ASSET_BLOCK_")):
        lines.pop()
    if not lines:
        return False
    last_line = lines[-1]
    if last_line.startswith("#") or last_line.startswith("```") or last_line.startswith("~~~") or last_line.startswith("|"):
        return False
    if last_line.count("(") != last_line.count(")") or last_line.count("[") != last_line.count("]"):
        return True
    if re.fullmatch(r"[-*]?\s*\*?\[[^\]]+\]\(https?://[^)\s]+\)\*?\.?", last_line):
        return False
    tail = re.sub(r"[*_`)\]\"]+$", "", last_line).strip()
    if not tail:
        return True
    return tail[-1] not in ".!?:"


class DebertaNliValidator:
    """Paragraph- & lexical-window bidirectional DeBERTa-v3 NLI validator."""

    def __init__(self, model_id: str = DEFAULT_NLI_MODEL, device: str = "cuda"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = device
        snap = (
            Path.home()
            / ".cache/huggingface/hub"
            / ("models--" + model_id.replace("/", "--"))
            / "snapshots"
            / DEFAULT_NLI_REV
        )
        src = str(snap) if snap.is_dir() else model_id
        self.tok = AutoTokenizer.from_pretrained(src, local_files_only=snap.is_dir())
        self.clf = AutoModelForSequenceClassification.from_pretrained(src, local_files_only=snap.is_dir()).to(device).eval()

    def _batch_probs(self, pairs: list[tuple[str, str]], bs: int = 24) -> list[tuple[float, float, float]]:
        if not pairs:
            return []
        out: list[tuple[float, float, float]] = []
        with self._torch.inference_mode():
            for i in range(0, len(pairs), bs):
                b = pairs[i : i + bs]
                enc = self.tok(
                    [p for p, _ in b],
                    [h for _, h in b],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to(self.device)
                probs = self.clf(**enc).logits.float().softmax(dim=-1).cpu().tolist()
                for row in probs:
                    out.append((row[0], row[1], row[2]))
        return out

    def score_pair(self, orig_md: str, cand_md: str) -> dict:
        orig_req = strip_md_to_plain_paras(orig_md, drop_redundant_eli5=True)
        orig_all = strip_md_to_plain_paras(orig_md, drop_redundant_eli5=False)
        cand_paras = strip_md_to_plain_paras(cand_md, drop_redundant_eli5=False)

        if not orig_req and not cand_paras:
            return {
                "fidelity_mode": "deberta_nli",
                "fwd_mean": 1.0,
                "fwd_min": 1.0,
                "rev_mean": 1.0,
                "max_contra": 0.0,
                "anchor_recall": 1.0,
                "composite": 1.0,
            }
        if not cand_paras:
            return {
                "fidelity_mode": "deberta_nli",
                "fwd_mean": 0.0,
                "fwd_min": 0.0,
                "rev_mean": 0.0,
                "max_contra": 1.0,
                "anchor_recall": 0.0,
                "composite": 0.0,
            }
        if not orig_req:
            orig_req = orig_all or cand_paras

        def _wins(ps):
            ws = list(ps)
            for i in range(len(ps) - 1):
                c = ps[i] + " " + ps[i + 1]
                if len(c.split()) <= 200:
                    ws.append(c)
            if len(" ".join(ps).split()) <= 230:
                ws.append(" ".join(ps))
            return list(dict.fromkeys(ws))

        cand_wins = _wins(cand_paras)
        orig_wins = _wins(orig_all or orig_req)

        fwd_probs = self._batch_probs([(cw, op) for op in orig_req for cw in cand_wins])
        ncw = len(cand_wins)
        fwd_entails = [max(r[0] for r in fwd_probs[i * ncw : (i + 1) * ncw]) for i in range(len(orig_req))]

        cand_claims = []
        for cp in cand_paras:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cp) if len(s.split()) >= 7]
            cand_claims.extend(sents if sents else [cp])

        def _wset(s: str) -> set[str]:
            return {w.lower() for w in WORD_RE.findall(s) if len(w) >= 3}

        orig_win_sets = [(ow, _wset(ow)) for ow in orig_wins]
        rev_pairs = []
        meta = []
        for cl in cand_claims:
            cs = _wset(cl)
            best_ow = max(orig_win_sets, key=lambda x: len(cs & x[1]) / max(1, len(cs)))[0]
            st = len(rev_pairs)
            for ow in orig_wins:
                rev_pairs.append((ow, cl))
            rev_pairs.append((best_ow, cl))
            meta.append((st, len(orig_wins)))

        rev_probs = self._batch_probs(rev_pairs)
        rev_entails = []
        contras = []
        for st, now in meta:
            wsl = rev_probs[st : st + now]
            lp = rev_probs[st + now]
            best_e = max(r[0] for r in wsl)
            rev_entails.append(best_e)
            contras.append(lp[2] if best_e < 0.45 else min(lp[2], min(r[2] for r in wsl)))

        fwd_mean = sum(fwd_entails) / len(fwd_entails)
        fwd_min = min(fwd_entails)
        rev_mean = sum(rev_entails) / len(rev_entails)
        max_contra = max(contras) if contras else 0.0
        anch = anchor_recall_score(orig_md, cand_md)["anchor_recall"]
        comp = 0.35 * fwd_mean + 0.25 * fwd_min + 0.25 * rev_mean + 0.15 * anch - 0.45 * max(0.0, max_contra - 0.25)
        return {
            "fidelity_mode": "deberta_nli",
            "fwd_mean": round(fwd_mean, 4),
            "fwd_min": round(fwd_min, 4),
            "rev_mean": round(rev_mean, 4),
            "max_contra": round(max_contra, 4),
            "anchor_recall": anch,
            "composite": round(comp, 4),
        }


def _slop_burden(diag: dict) -> int:
    return (
        diag["deslopper_errors"] * 4
        + diag["deslopper_warns"]
        + diag["trailing_ing_count"] * 2
        + diag["ascii_emdashes"]
    )


class BaseGadsbyEngine:
    """Shared routing, scoring, strict accept-or-keep-original gating, and document orchestration."""

    nli: DebertaNliValidator | None = None

    def _generate_candidates(
        self,
        adapter_role: str,
        user_prompt: str,
        masked_md: str,
        n_sampled: int = 0,
        temp: float = 0.65,
        seed: int = 20261228,
    ) -> list[dict]:
        raise NotImplementedError

    def _score_fidelity(self, orig_unmasked: str, cand_unmasked: str) -> dict:
        if self.nli is not None:
            return self.nli.score_pair(orig_unmasked, cand_unmasked)
        anch = anchor_recall_score(orig_unmasked, cand_unmasked)["anchor_recall"]
        return {
            "fidelity_mode": "anchor_only",
            "fwd_mean": None,
            "fwd_min": None,
            "rev_mean": None,
            "max_contra": None,
            "anchor_recall": anch,
            "composite": None,
        }

    def _score_candidate(
        self,
        orig_unmasked: str,
        cand_unmasked: str,
        expected_urls: set[str],
        expected_blocks: set[str],
        route: str,
    ) -> dict:
        ok, issues, det = verify_section_rewrite(orig_unmasked, cand_unmasked)
        d_new = det["new"]
        present_urls = set(extract_all_links(cand_unmasked))
        missing_urls = sorted(expected_urls - present_urls)
        missing_blocks = [b for b in expected_blocks if b not in cand_unmasked]
        trunc = looks_truncated(cand_unmasked)
        over_trunc = any(i.startswith("over_truncated") or i == "empty_output" for i in issues)
        w_edit = word_edit_pct(orig_unmasked, cand_unmasked)
        nli_sc = self._score_fidelity(orig_unmasked, cand_unmasked)
        has_nli = nli_sc.get("fidelity_mode") == "deberta_nli" and nli_sc.get("composite") is not None

        if has_nli:
            nli_base_ok = nli_sc["max_contra"] < 0.55 and nli_sc["fwd_min"] >= 0.30
            nli_surg_ok = nli_sc["max_contra"] < 0.45 and nli_sc["fwd_min"] >= 0.45
            tie_score = float(nli_sc["composite"])
        else:
            nli_base_ok = True
            nli_surg_ok = True
            tie_score = float(nli_sc["anchor_recall"])

        fidelity_ok = (
            bool(cand_unmasked.strip())
            and len(missing_urls) == 0
            and len(missing_blocks) == 0
            and not trunc
            and not over_trunc
            and nli_base_ok
            and nli_sc["anchor_recall"] >= 0.80
        )
        slop_burden = _slop_burden(d_new)

        if route == "structural_aggressive":
            struct_left = (
                (6 if d_new["has_template"] else 0)
                + (4 if d_new["has_bold_bullets"] else 0)
                + (3 if w_edit < 18.0 else 0)
            )
            rkey = (
                0 if not missing_urls and not missing_blocks else 1,
                0 if not trunc and not over_trunc else 1,
                0 if fidelity_ok else 1,
                struct_left + slop_burden,
                -round(tie_score, 2),
            )
        elif route == "surgical_paragraph":
            fidelity_ok = fidelity_ok and nli_surg_ok and nli_sc["anchor_recall"] >= 0.90
            rkey = (
                0 if not missing_urls and not missing_blocks else 1,
                0 if not trunc and not over_trunc else 1,
                0 if fidelity_ok else 1,
                1 if w_edit > 44.0 else 0,
                slop_burden,
                -round(tie_score, 2),
                round(w_edit, 1),
            )
        else:
            rkey = (
                0 if not missing_urls and not missing_blocks else 1,
                0 if not trunc and not over_trunc else 1,
                0 if fidelity_ok else 1,
                1 if w_edit > 52.0 else 0,
                slop_burden,
                -round(tie_score, 2),
            )

        return {
            "text": cand_unmasked,
            "verified_clean": ok and not missing_urls and not missing_blocks and not trunc and not over_trunc,
            "issues": issues,
            "diag": d_new,
            "word_edit_pct": w_edit,
            "missing_urls": missing_urls,
            "missing_blocks": len(missing_blocks),
            "truncated": trunc or over_trunc,
            "nli": nli_sc,
            "fidelity_ok": fidelity_ok,
            "rank_key": rkey,
        }

    def _is_acceptable_candidate(self, cand: dict, orig_burden: int | None = None, require_burden_drop: bool = False) -> bool:
        if not cand["text"].strip():
            return False
        if cand["missing_urls"] or cand["missing_blocks"] or cand["truncated"] or not cand["fidelity_ok"]:
            return False
        if require_burden_drop and orig_burden is not None:
            if _slop_burden(cand["diag"]) >= orig_burden:
                return False
        return True

    def _fallback_original_result(self, orig_md: str, route: str, n_chunks: int = 1) -> dict:
        diag = lint_markdown(orig_md)
        has_nli = self.nli is not None
        return {
            "text": orig_md,
            "verified_clean": False,
            "issues": ["fallback_kept_original"],
            "diag": diag,
            "word_edit_pct": 0.0,
            "missing_urls": [],
            "missing_blocks": 0,
            "truncated": False,
            "nli": {
                "fidelity_mode": "deberta_nli" if has_nli else "anchor_only",
                "fwd_mean": 1.0 if has_nli else None,
                "fwd_min": 1.0 if has_nli else None,
                "rev_mean": 1.0 if has_nli else None,
                "max_contra": 0.0 if has_nli else None,
                "anchor_recall": 1.0,
                "composite": 1.0 if has_nli else None,
            },
            "fidelity_ok": True,
            "fallback_kept_original": True,
            "route": route,
            "n_chunks": n_chunks,
        }

    def rewrite_section(self, orig_md: str, mode: str = "auto", seed: int = 20261228) -> dict:
        masked_md, tok_to_url, block_map = mask_markdown_full(orig_md)
        rt = classify_section_route(masked_md, requested_mode=mode)
        route = rt["route"]

        if route == "passthrough":
            res = self._fallback_original_result(orig_md, route="passthrough", n_chunks=1)
            res["verified_clean"] = True
            res["issues"] = []
            res["fallback_kept_original"] = False
            return res

        expected_urls = set(extract_all_links(orig_md))
        expected_block_vals = set(block_map.values())

        if route == "structural_aggressive":
            up = build_gadsby_prompt(masked_md, "aggressive")
            scored = []

            def _eval(raw_cands):
                for rc in raw_cands:
                    unm = reattach_verbatim_anchor_links(orig_md, unmask_markdown_full(rc["masked_text"], tok_to_url, block_map))
                    sc = self._score_candidate(orig_md, unm, expected_urls, expected_block_vals, route)
                    sc["adapter"] = rc["adapter"]
                    sc["greedy"] = rc["greedy"]
                    scored.append(sc)

            _eval(self._generate_candidates("dpo", up, masked_md, n_sampled=0, seed=seed))
            g0 = scored[0]
            if not (
                g0["verified_clean"]
                and g0["fidelity_ok"]
                and not g0["diag"]["has_template"]
                and not g0["diag"]["has_bold_bullets"]
                and g0["diag"]["ascii_emdashes"] == 0
            ):
                _eval(self._generate_candidates("dpo", up, masked_md, n_sampled=2, temp=0.66, seed=seed))
            if not any(c["fidelity_ok"] and not c["diag"]["has_template"] and not c["diag"]["has_bold_bullets"] for c in scored):
                _eval(self._generate_candidates("sft", up, masked_md, n_sampled=0, seed=seed + 11))

            acceptable = [c for c in scored if self._is_acceptable_candidate(c)]
            if not acceptable:
                return self._fallback_original_result(orig_md, route=f"{route}_fallback_orig", n_chunks=1)

            best = min(acceptable, key=lambda c: (c["rank_key"], 0 if c["greedy"] else 1))
            best.pop("rank_key", None)
            best["route"] = route
            best["n_chunks"] = 1
            best["fallback_kept_original"] = False
            return best

        if route == "surgical_paragraph":
            # Split with capturing separator so exact indentation & blank-line spacing survive untouched
            parts = re.split(r"(\n{2,})", masked_md)
            rebuilt_parts: list[str] = []
            edited_blocks = 0
            b_i = 0
            for part in parts:
                if not part or part.startswith("\n"):
                    rebuilt_parts.append(part)
                    continue
                b_i += 1
                orig_b = unmask_markdown_full(part, tok_to_url, block_map)
                stripped_b = part.strip()
                if (
                    not stripped_b
                    or stripped_b.startswith("#")
                    or stripped_b in ("---", "***", "___")
                    or stripped_b.startswith("[[ASSET_BLOCK_")
                    or stripped_b.startswith("[[CODE_BLOCK_")
                    or _is_indented_code_block(orig_b)
                ):
                    rebuilt_parts.append(orig_b)
                    continue

                norm_bar = normalize_source_citation_bar(orig_b)
                if norm_bar is not None:
                    rebuilt_parts.append(norm_bar)
                    edited_blocks += 1
                    continue

                bd = lint_markdown(part)
                if bd["deslopper_total"] == 0 and bd["trailing_ing_count"] == 0 and bd["ascii_emdashes"] == 0:
                    rebuilt_parts.append(orig_b)
                    continue

                edited_blocks += 1
                lead_ws = part[: len(part) - len(part.lstrip(" \t"))]
                prefix, label_colon, body_masked = split_surgical_callout_prefix(part)
                exp_u = set(extract_all_links(orig_b))
                exp_b = {v for k, v in block_map.items() if k in part}
                orig_burden = _slop_burden(bd)
                scored_b = []

                def _eval_b(raw_cands):
                    for rc in raw_cands:
                        cand_with_prefix = reattach_surgical_callout_prefix(prefix, label_colon, rc["masked_text"])
                        if lead_ws and cand_with_prefix and not cand_with_prefix.startswith(lead_ws):
                            cand_with_prefix = lead_ws + cand_with_prefix
                        unm = reattach_verbatim_anchor_links(
                            orig_b, unmask_markdown_full(cand_with_prefix, tok_to_url, block_map)
                        )
                        sc = self._score_candidate(orig_b, unm, exp_u, exp_b, route)
                        sc["adapter"] = rc["adapter"]
                        sc["greedy"] = rc["greedy"]
                        scored_b.append(sc)

                up_p = build_gadsby_prompt(body_masked, "surgical")
                _eval_b(self._generate_candidates("sft", up_p, body_masked, n_sampled=0, seed=seed + b_i * 17))
                if not any(c["verified_clean"] and c["fidelity_ok"] and c["diag"]["ascii_emdashes"] == 0 for c in scored_b):
                    _eval_b(self._generate_candidates("sft", up_p, body_masked, n_sampled=2, temp=0.45, seed=seed + b_i * 29))
                if not any(c["verified_clean"] and c["fidelity_ok"] and c["diag"]["ascii_emdashes"] == 0 for c in scored_b):
                    _eval_b(self._generate_candidates("dpo", up_p, body_masked, n_sampled=0, seed=seed + b_i * 31))
                    _eval_b(self._generate_candidates("dpo", up_p, body_masked, n_sampled=2, temp=0.48, seed=seed + b_i * 37))

                acceptable_b = [
                    c for c in scored_b if self._is_acceptable_candidate(c, orig_burden=orig_burden, require_burden_drop=True)
                ]
                if not acceptable_b:
                    rebuilt_parts.append(orig_b)
                else:
                    best_b = min(acceptable_b, key=lambda c: (c["rank_key"], 0 if c["greedy"] else 1))
                    rebuilt_parts.append(best_b["text"])

            joined_p = "".join(rebuilt_parts)
            final_p = self._score_candidate(orig_md, joined_p, expected_urls, expected_block_vals, route)
            final_p.pop("rank_key", None)
            final_p["route"] = route
            final_p["n_chunks"] = max(1, edited_blocks)
            final_p["fallback_kept_original"] = joined_p == orig_md
            return final_p

        # `cohesive_surgical`
        masked_chunks = split_cohesive_chunks(masked_md, target_max_words=230)
        rebuilt = []
        for c_i, m_chunk in enumerate(masked_chunks):
            cd = lint_markdown(m_chunk)
            orig_c = unmask_markdown_full(m_chunk, tok_to_url, block_map)
            if cd["deslopper_total"] == 0 and cd["trailing_ing_count"] == 0 and cd["ascii_emdashes"] == 0:
                rebuilt.append(orig_c)
                continue

            exp_u = set(extract_all_links(orig_c))
            exp_b = {v for k, v in block_map.items() if k in m_chunk}
            orig_burden_c = _slop_burden(cd)
            scored_c = []

            def _eval_c(raw_cands):
                for rc in raw_cands:
                    unm = reattach_verbatim_anchor_links(orig_c, unmask_markdown_full(rc["masked_text"], tok_to_url, block_map))
                    sc = self._score_candidate(orig_c, unm, exp_u, exp_b, route)
                    sc["adapter"] = rc["adapter"]
                    sc["greedy"] = rc["greedy"]
                    scored_c.append(sc)

            up_s = build_gadsby_prompt(m_chunk, "surgical")
            _eval_c(self._generate_candidates("sft", up_s, m_chunk, n_sampled=0, seed=seed + c_i * 19))
            if not any(c["verified_clean"] and c["fidelity_ok"] and c["diag"]["ascii_emdashes"] == 0 for c in scored_c):
                _eval_c(self._generate_candidates("dpo", up_s, m_chunk, n_sampled=0, seed=seed + c_i * 23))
                _eval_c(self._generate_candidates("dpo", up_s, m_chunk, n_sampled=1, temp=0.52, seed=seed + c_i * 31))
            if not any(c["verified_clean"] and c["fidelity_ok"] and c["diag"]["ascii_emdashes"] == 0 for c in scored_c):
                _eval_c(self._generate_candidates("sft", build_gadsby_prompt(m_chunk, "aggressive"), m_chunk, n_sampled=0, seed=seed + c_i * 41))

            acceptable_c = [
                c for c in scored_c if self._is_acceptable_candidate(c, orig_burden=orig_burden_c, require_burden_drop=True)
            ]
            if not acceptable_c:
                rebuilt.append(orig_c)
            else:
                best_c = min(acceptable_c, key=lambda c: (c["rank_key"], 0 if c["greedy"] else 1))
                rebuilt.append(best_c["text"])

        joined = "\n\n".join(rebuilt)
        final_sc = self._score_candidate(orig_md, joined, expected_urls, expected_block_vals, route)
        final_sc.pop("rank_key", None)
        final_sc["route"] = route
        final_sc["n_chunks"] = len(masked_chunks)
        final_sc["fallback_kept_original"] = joined == orig_md
        return final_sc

    def rewrite_document(self, doc_md: str, mode: str = "auto", doc_name: str = "document.md") -> dict:
        t0 = time.time()
        before_diag = lint_markdown(doc_md)
        frontmatter, segments = split_document_sections(doc_md)
        out_parts = []
        sec_reports = []
        sec_num = 0
        prose_secs = sum(1 for s in segments if s["kind"] == "section")

        for seg in segments:
            if seg["kind"] != "section":
                out_parts.append(seg["markdown"])
                continue
            sec_num += 1
            res = self.rewrite_section(seg["markdown"], mode=mode, seed=20261228 + sec_num * 97)
            out_parts.append(res["text"])
            orig_d = lint_markdown(seg["markdown"])
            nli_comp = res["nli"].get("composite")
            fid_mode = res["nli"].get("fidelity_mode", "anchor_only")
            sec_reports.append(
                {
                    "section_idx": sec_num,
                    "route": res["route"],
                    "n_chunks": res["n_chunks"],
                    "word_edit_pct": res["word_edit_pct"],
                    "tells_before": orig_d["deslopper_total"],
                    "tells_after": res["diag"]["deslopper_total"],
                    "ing_before": orig_d["trailing_ing_count"],
                    "ing_after": res["diag"]["trailing_ing_count"],
                    "fidelity_mode": fid_mode,
                    "nli_composite": nli_comp,
                    "anchor_recall": res["nli"].get("anchor_recall"),
                    "fallback_kept_original": bool(res.get("fallback_kept_original", False)),
                    "orig_markdown": seg["markdown"],
                    "rewritten_markdown": res["text"],
                }
            )
            fid_str = f"NLI={nli_comp:.3f}" if nli_comp is not None else f"anchor={res['nli'].get('anchor_recall', 1.0):.3f}"
            _log(
                f"  [{doc_name} {sec_num}/{prose_secs}] route={res['route']:21s} | "
                f"tells {orig_d['deslopper_total']}->{res['diag']['deslopper_total']} | "
                f"-ing {orig_d['trailing_ing_count']}->{res['diag']['trailing_ing_count']} | "
                f"edit={res['word_edit_pct']:4.1f}% | {fid_str}"
            )

        repaired_md = frontmatter + "\n\n".join(out_parts) + ("\n" if doc_md.endswith("\n") or out_parts else "")
        after_diag = lint_markdown(repaired_md)
        missing_doc_urls = sorted(set(before_diag["urls"]) - set(after_diag["urls"]))
        nli_vals = [s["nli_composite"] for s in sec_reports if s["nli_composite"] is not None]
        mean_nli = round(sum(nli_vals) / len(nli_vals), 4) if nli_vals else None
        anch_vals = [s["anchor_recall"] for s in sec_reports if s["anchor_recall"] is not None]
        mean_anch = round(sum(anch_vals) / len(anch_vals), 4) if anch_vals else 1.0

        return {
            "doc_name": doc_name,
            "elapsed_sec": round(time.time() - t0, 1),
            "repaired_markdown": repaired_md,
            "before": before_diag,
            "after": after_diag,
            "urls_preserved": f"{len(before_diag['urls']) - len(missing_doc_urls)}/{len(before_diag['urls'])}",
            "missing_urls": missing_doc_urls,
            "word_edit_pct": word_edit_pct(doc_md, repaired_md),
            "fidelity_mode": "deberta_nli" if nli_vals else "anchor_only",
            "mean_nli_composite": mean_nli,
            "mean_anchor_recall": mean_anch,
            "sections": sec_reports,
        }


class GadsbyEngine(BaseGadsbyEngine):
    """Loads `google/gemma-4-E4B-it` + dual Rank-16 LoRA adapters (`adapter_sft` & `adapter_dpo`) + optional NLI."""

    def __init__(
        self,
        adapters_dir: str | Path | None = None,
        hf_repo: str | None = None,
        base_model_id: str = DEFAULT_BASE_MODEL,
        use_nli: bool = True,
        device: str = "cuda",
    ):
        import torch
        from huggingface_hub import hf_hub_download
        from peft import PeftModel
        from safetensors import safe_open
        from transformers import AutoConfig, AutoTokenizer, Gemma4ForCausalLM

        self._torch = torch
        self.device = device

        if not os.environ.get("HF_TOKEN"):
            tp = Path.home() / ".cache/huggingface/token"
            if tp.exists():
                os.environ["HF_TOKEN"] = tp.read_text(encoding="utf-8").strip()

        if adapters_dir is None and hf_repo is None:
            repo_root = Path(__file__).resolve().parents[1]
            for cand_sub in ("runs/hf-release-staging", "runs/gadsby-gemma4-apache2"):
                cand_dir = repo_root / cand_sub
                if (cand_dir / "adapter_dpo/adapter_model.safetensors").exists():
                    adapters_dir = cand_dir
                    break
            if adapters_dir is None:
                raise FileNotFoundError(
                    "Pass --adapters-dir <dir containing adapter_sft & adapter_dpo> or --hf-repo <org/repo>."
                )

        _log(f"Loading text-only {base_model_id} onto {device}...")
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(base_model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        cfg = AutoConfig.from_pretrained(base_model_id)
        text_cfg = getattr(cfg, "text_config", cfg)
        sf_path = hf_hub_download(repo_id=base_model_id, filename="model.safetensors")

        with torch.device("meta"):
            base_m = Gemma4ForCausalLM(text_cfg)

        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if device == "cuda" else 0.0
        offload_ple = device == "cuda" and total_vram_gb < 22.0 and hasattr(base_m.model, "embed_tokens_per_layer")

        expected_keys = {n for n, _ in base_m.named_parameters()} | {n for n, _ in base_m.named_buffers()}
        sd = {}
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.language_model."):
                    nk = "model." + k[len("model.language_model.") :]
                elif k.startswith("model.") and not k.startswith(
                    ("model.vision_tower", "model.audio_tower", "model.embed_vision", "model.embed_audio")
                ):
                    nk = k
                else:
                    continue
                if nk not in expected_keys:
                    continue
                tdev = "cpu" if (offload_ple and "embed_tokens_per_layer" in nk) else device
                sd[nk] = f.get_tensor(k).to(dtype=torch.bfloat16, device=tdev)

        missing, _ = base_m.load_state_dict(sd, strict=False, assign=True)
        non_head = [m for m in missing if m != "lm_head.weight"]
        if non_head:
            raise RuntimeError(f"Missing weights loading {base_model_id}: {non_head[:6]}")
        del sd
        base_m.lm_head.weight = base_m.model.embed_tokens.weight
        base_m.model.embed_tokens.embed_scale = torch.tensor(text_cfg.hidden_size**0.5, dtype=torch.bfloat16, device=device)
        if hasattr(base_m.model, "embed_tokens_per_layer"):
            ple_dev = "cpu" if offload_ple else device
            base_m.model.embed_tokens_per_layer.embed_scale = torch.tensor(
                text_cfg.hidden_size_per_layer_input**0.5, dtype=torch.bfloat16, device=ple_dev
            )
        rot_cls = type(base_m.model.rotary_emb)
        try:
            base_m.model.rotary_emb = rot_cls(text_cfg, device=device)
        except TypeError:
            base_m.model.rotary_emb = rot_cls(text_cfg).to(device)
        if offload_ple:
            ple_mod = base_m.model.embed_tokens_per_layer.cpu()

            class _CpuPLE(torch.nn.Module):
                def __init__(self, mod):
                    super().__init__()
                    self.ple = mod

                def forward(self, input_ids):
                    return self.ple(input_ids.cpu()).to(device=input_ids.device, non_blocking=True)

            base_m.model.embed_tokens_per_layer = _CpuPLE(ple_mod)
        base_m.eval()

        if adapters_dir is not None:
            adir = Path(adapters_dir)
            self.pm = PeftModel.from_pretrained(base_m, str(adir / "adapter_sft"), adapter_name="sft")
            self.pm.load_adapter(str(adir / "adapter_dpo"), adapter_name="dpo")
        else:
            self.pm = PeftModel.from_pretrained(base_m, hf_repo, subfolder="adapter_sft", adapter_name="sft")
            self.pm.load_adapter(hf_repo, subfolder="adapter_dpo", adapter_name="dpo")
        self.pm.eval()

        self.nli = DebertaNliValidator(device=device) if use_nli else None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        vram = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        _log(f"Ready in {time.time() - t0:.1f}s | GPU memory: {vram:.2f} GB")

    def _stop_ids(self) -> list[int]:
        sids = []
        if self.tok.eos_token_id is not None:
            sids.append(self.tok.eos_token_id)
        gc_eos = getattr(getattr(self.pm, "generation_config", None), "eos_token_id", None)
        if isinstance(gc_eos, int) and gc_eos not in sids:
            sids.append(gc_eos)
        elif isinstance(gc_eos, (list, tuple)):
            for x in gc_eos:
                if x not in sids:
                    sids.append(x)
        tid = self.tok.convert_tokens_to_ids("<turn|>")
        if isinstance(tid, int) and tid >= 0 and tid not in sids:
            sids.append(tid)
        return sids

    @staticmethod
    def _clean_gen(raw: str) -> str:
        t = re.sub(r"<\|thought>.*?<thought\|>", "", raw, flags=re.DOTALL)
        for stop_tag in ("<turn|>", "<|turn>", "<end_of_turn>", "<eos>"):
            if stop_tag in t:
                t = t.split(stop_tag, 1)[0]
        t = t.strip()
        if t.startswith("```markdown\n") and t.endswith("\n```") and t.count("```") == 2:
            t = t[len("```markdown\n") : -len("\n```")].strip()
        return t

    def _generate_candidates(
        self,
        adapter_role: str,
        user_prompt: str,
        masked_md: str,
        n_sampled: int = 0,
        temp: float = 0.65,
        seed: int = 20261228,
    ) -> list[dict]:
        torch = self._torch
        self.pm.set_adapter(adapter_role)
        stop_ids = self._stop_ids()
        prompt_str = self.tok.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = self.tok(prompt_str, return_tensors="pt").to(self.device)
        in_len = enc["input_ids"].shape[1]
        max_new = min(1750, max(320, int(len(masked_md.split()) * 2.45) + 200))

        out = []
        with torch.inference_mode():
            if n_sampled == 0:
                g_out = self.pm.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    eos_token_id=stop_ids,
                    pad_token_id=self.tok.pad_token_id,
                )
                out.append(
                    {
                        "adapter": adapter_role,
                        "greedy": True,
                        "masked_text": self._clean_gen(self.tok.decode(g_out[0, in_len:], skip_special_tokens=False)),
                    }
                )
                del g_out
            else:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                s_out = self.pm.generate(
                    **enc,
                    max_new_tokens=max_new,
                    num_return_sequences=n_sampled,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.92,
                    eos_token_id=stop_ids,
                    pad_token_id=self.tok.pad_token_id,
                )
                for k in range(n_sampled):
                    out.append(
                        {
                            "adapter": adapter_role,
                            "greedy": False,
                            "masked_text": self._clean_gen(self.tok.decode(s_out[k, in_len:], skip_special_tokens=False)),
                        }
                    )
                del s_out
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out


_BATCH_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gadsby Deslop Report</title>
<style>
  :root { --bg:#f3f5f2; --card:#fff; --ink:#172426; --muted:#536669; --line:#d3ddd8; --accent:#145950; --good:#146c3a; --good-bg:#e6f6ec; --bad:#9e2620; --bad-bg:#fce9e8; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:15.5px/1.6 system-ui,-apple-system,sans-serif; }
  main { max-width:1480px; margin:0 auto; padding:28px 24px 64px; }
  h1 { font:700 30px/1.2 Georgia,serif; margin:0 0 8px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; margin-bottom:18px; }
  table { width:100%; border-collapse:collapse; font-size:13.8px; }
  th,td { padding:9px 12px; border-bottom:1px solid #e6ece8; text-align:right; }
  th:first-child,td:first-child { text-align:left; font-weight:600; }
  thead th { background:#eaf0ed; color:var(--accent); }
  .card-head { padding:10px 18px; background:#eaf0ed; border-bottom:1px solid var(--line); display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:14px; }
  .cols { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); }
  .col { padding:18px 22px; border-right:1px solid var(--line); }
  .col:last-child { border-right:0; }
  .col h3 { margin:0 0 10px; font-size:14.5px; color:var(--accent); }
  .md { font:16px/1.68 Georgia,serif; white-space:pre-wrap; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font:600 12px/1.4 system-ui,sans-serif; }
  .pill.good { background:var(--good-bg); color:var(--good); }
  .pill.bad { background:var(--bad-bg); color:var(--bad); }
  select { padding:7px 12px; border:1px solid var(--line); border-radius:7px; font:600 13.5px system-ui,sans-serif; margin-bottom:14px; }
</style>
</head>
<body>
<main>
  <h1>Gadsby-Gemma4 v1.1 &mdash; Before / After Markdown Repair</h1>
  <div class="card" id="sum"></div>
  <select id="doc-sel" onchange="render()"></select>
  <div id="cards"></div>
</main>
<script>
const DOCS = __DOCS__;
function esc(s){ return String(s??'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function fmtFid(d){ return d.mean_nli_composite != null ? ('NLI ' + d.mean_nli_composite) : ('Anchor ' + (d.mean_anchor_recall ?? 'n/a') + ' (no NLI)'); }
function fmtSecFid(s){ return s.nli_composite != null ? ('NLI ' + s.nli_composite) : ('Anchor ' + (s.anchor_recall ?? 'n/a')); }
function init(){
  let h = '<table><thead><tr><th>Document</th><th>Words</th><th>Tells (Before &rarr; After)</th><th>Trailing -ing (Before &rarr; After)</th><th>URLs Intact</th><th>Word Edit %</th><th>Fidelity</th></tr></thead><tbody>';
  const sel = document.getElementById('doc-sel');
  sel.innerHTML = '<option value="all">All Repaired Documents ('+DOCS.length+')</option>';
  for(const d of DOCS){
    h += `<tr><td>${esc(d.doc_name)}</td><td>${d.before.n_prose_words} &rarr; ${d.after.n_prose_words}</td><td><strong>${d.before.deslopper_total} &rarr; ${d.after.deslopper_total}</strong></td><td><strong>${d.before.trailing_ing_count} &rarr; ${d.after.trailing_ing_count}</strong></td><td>${esc(d.urls_preserved)}</td><td>${d.word_edit_pct}%</td><td>${esc(fmtFid(d))}</td></tr>`;
    const o = document.createElement('option'); o.value = d.doc_name; o.textContent = d.doc_name; sel.appendChild(o);
  }
  document.getElementById('sum').innerHTML = h + '</tbody></table>';
  render();
}
function render(){
  const f = document.getElementById('doc-sel').value;
  let h = '';
  for(const d of DOCS.filter(x => f === 'all' || x.doc_name === f)){
    for(const s of d.sections){
      h += `<div class="card"><div class="card-head"><div><strong>${esc(d.doc_name)}</strong> &middot; Section ${s.section_idx} (<code>${esc(s.route)}</code>)</div><div><span class="pill bad">Before: ${s.tells_before} tells, ${s.ing_before} -ing</span> <span class="pill good">After: ${s.tells_after} tells, ${s.ing_after} -ing (${s.word_edit_pct}% edit, ${esc(fmtSecFid(s))})</span></div></div><div class="cols"><div class="col"><h3>Original Markdown</h3><div class="md">${esc(s.orig_markdown)}</div></div><div class="col"><h3>Gadsby-Gemma4 v1.1</h3><div class="md">${esc(s.rewritten_markdown)}</div></div></div></div>`;
    }
  }
  document.getElementById('cards').innerHTML = h;
}
init();
</script>
</body>
</html>
"""


def render_batch_html_report(reports: list[dict]) -> str:
    slim = [{k: v for k, v in r.items() if k != "repaired_markdown"} for r in reports]
    return _BATCH_HTML_TEMPLATE.replace("__DOCS__", _safe_json_for_html_script(slim))


def _collect_md_files(input_path: Path, recursive: bool = False) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        it = input_path.rglob("*.md") if recursive else input_path.glob("*.md")
        return sorted(p for p in it if p.is_file() and not p.name.endswith(".gadsby.md"))
    raise FileNotFoundError(f"Input path not found: {input_path}")


def run_lint_cli(args) -> int:
    in_path = Path(args.input)
    recursive = bool(getattr(args, "recursive", False))
    files = _collect_md_files(in_path, recursive=recursive)
    skipped_sub_md = 0
    if in_path.is_dir() and not recursive:
        all_rec = _collect_md_files(in_path, recursive=True)
        skipped_sub_md = max(0, len(all_rec) - len(files))

    rows = []
    for p in files:
        txt = p.read_text(encoding="utf-8")
        d = lint_markdown(txt)
        rel_name = str(p.relative_to(in_path)) if in_path.is_dir() else p.name
        rows.append({"file": rel_name, "path": str(p), **d})

    rows.sort(key=lambda r: r["slop_per_1kw"], reverse=True)
    shown = rows[: args.top] if args.top else rows

    print(f"Scanned {len(rows)} Markdown file(s) from {in_path}:")
    if skipped_sub_md > 0:
        print(f"Note: skipped {skipped_sub_md} Markdown file(s) in subdirectories (pass --recursive to include them).")
    print(f"{'File':42s} | {'Words':>6s} | {'Tells(E/W)':>11s} | {'-ing':>4s} | {'`--`':>4s} | {'Slop/1kw':>8s}")
    print("-" * 89)
    for r in shown:
        t_str = f"{r['deslopper_total']}({r['deslopper_errors']}/{r['deslopper_warns']})"
        print(
            f"{r['file'][:42]:42s} | {r['n_prose_words']:6d} | {t_str:>11s} | "
            f"{r['trailing_ing_count']:4d} | {r['ascii_emdashes']:4d} | {r['slop_per_1kw']:8.2f}"
        )
        if len(files) == 1:
            for s in r["smells"][:20]:
                print(f"  L{s['line']:03d} [{s['tier']:5s}] {s['name']:22s}: {s['context'].strip()!r}")
            for ing in r["trailing_ing_examples"]:
                print(f"       [syntax] trailing-ing          : {ing!r}")

    if args.json:
        out_j = Path(args.json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON lint report -> {out_j}")

    if getattr(args, "fail_on_slop", False):
        has_slop = any(
            r["deslopper_total"] > 0 or r["trailing_ing_count"] > 0 or r["ascii_emdashes"] > 0 for r in rows
        )
        if has_slop:
            return 1
    return 0


def run_deslop_cli(args) -> int:
    in_path = Path(args.input)
    recursive = bool(getattr(args, "recursive", False))
    files = _collect_md_files(in_path, recursive=recursive)
    if not files:
        raise ValueError(f"No Markdown files found in {in_path}")

    if args.sort_worst and len(files) > 1:
        scored_files = [(lint_markdown(p.read_text(encoding="utf-8"))["slop_per_1kw"], p) for p in files]
        scored_files.sort(key=lambda x: x[0], reverse=True)
        files = [p for _, p in scored_files]
    if args.limit:
        files = files[: args.limit]

    backend = getattr(args, "backend", "cuda")
    if backend != "cuda":
        from cli.backends import HttpGadsbyEngine

        engine = HttpGadsbyEngine(
            backend=backend,
            model_aggressive=getattr(args, "ollama_model", "gadsby"),
            model_surgical=getattr(args, "ollama_surgical_model", None),
            api_base=getattr(args, "api_base", None),
            allow_remote_api=bool(getattr(args, "allow_remote_api", False)),
        )
        _log(
            f"Using HTTP backend='{backend}' at {engine.api_base} "
            f"(model={engine.model_aggressive}, surgical={engine.model_surgical}, fidelity=anchor_only)"
        )
    else:
        engine = GadsbyEngine(
            adapters_dir=args.adapters_dir,
            hf_repo=args.hf_repo,
            base_model_id=args.base_model,
            use_nli=not args.no_nli,
            device=args.device,
        )

    out_arg = Path(args.output) if args.output else None
    batch_reports = []
    for idx, fpath in enumerate(files, 1):
        if in_path.is_file():
            dest = out_arg if out_arg else fpath.with_name(fpath.stem + ".gadsby.md")
            if dest.is_dir():
                dest = dest / (fpath.stem + ".gadsby.md")
        else:
            out_dir = out_arg if out_arg else (in_path / "gadsby_repaired")
            rel_parent = fpath.parent.relative_to(in_path)
            (out_dir / rel_parent).mkdir(parents=True, exist_ok=True)
            dest = out_dir / rel_parent / (fpath.stem + ".gadsby.md")

        if getattr(args, "skip_existing", False) and dest.exists():
            _log(f"=== [{idx}/{len(files)}] Skipping existing {dest.name} ===")
            continue

        _log(f"=== [{idx}/{len(files)}] Deslopping {fpath.name} (mode={args.mode}) ===")
        doc_md = fpath.read_text(encoding="utf-8")
        rep = engine.rewrite_document(doc_md, mode=args.mode, doc_name=fpath.name)

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rep["repaired_markdown"], encoding="utf-8")
        rep["output_path"] = str(dest)
        batch_reports.append(rep)
        fid_log = (
            f"NLI={rep['mean_nli_composite']}"
            if rep["mean_nli_composite"] is not None
            else f"anchor={rep['mean_anchor_recall']} (no NLI)"
        )
        _log(
            f"Saved {dest} | tells {rep['before']['deslopper_total']}->{rep['after']['deslopper_total']} "
            f"(err {rep['before']['deslopper_errors']}->{rep['after']['deslopper_errors']}) | "
            f"-ing {rep['before']['trailing_ing_count']}->{rep['after']['trailing_ing_count']} | "
            f"URLs {rep['urls_preserved']} | edit={rep['word_edit_pct']}% | {fid_log}"
        )

    if args.report_json:
        rj = Path(args.report_json)
        rj.parent.mkdir(parents=True, exist_ok=True)
        slim = [{k: v for k, v in r.items() if k != "repaired_markdown"} for r in batch_reports]
        rj.write_text(json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")
        _log(f"Saved JSON report -> {rj}")

    if args.report_html:
        rh = Path(args.report_html)
        rh.parent.mkdir(parents=True, exist_ok=True)
        rh.write_text(render_batch_html_report(batch_reports), encoding="utf-8")
        _log(f"Saved interactive HTML viewer -> {rh}")
    return 0
