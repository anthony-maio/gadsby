"""Gadsby-Gemma4 v1.1 Reliability & Fidelity Utilities (No Retraining Required):

1. Lossless Markdown URL & Fenced-Code Placeholder Masking (`https://u.gadsby/k`, `[[CODE_BLOCK_k]]`)
   - Saves 300-500 tokens on citation-heavy sections, prevents URL-slug false positives (e.g. `state-of-the-art` in URLs),
     and prevents token-by-token URL corruption or mid-URL truncation.
2. Structure-Aware Auto-Router & Cohesive Paragraph-Group Chunker:
   - `passthrough`: 0-tell, 0-`-ing`, no template/bold-bullet/double-hyphen prose -> 0.0% no-harm churn.
   - `structural_aggressive`: `**Detail:**`/`**ELI5:**`/`**Impact:**` templates, `- **Bold:**` bullet walls,
     `>= 2` error tells, or `>= 18.0` slop/1kw -> full-section structural dissolution (`adapter_dpo` + `adapter_sft` pool).
   - `cohesive_surgical`: already-cohesive multi-paragraph essay prose with localized warn/punctuation/`-ing` tells ->
     paragraph-group chunking (~220w chunks; clean chunks untouched, dirty chunks edited surgically across `sft` + `dpo`).
3. Claim- & Lexical-Window Bidirectional DeBERTa-v3 NLI + Numeric/Acronym Anchor Validator:
   - Evaluates paragraph-level forward recall, lexical-match contradiction (`P_contradict`), and technical/numeric anchor
     preservation without 512-token truncation loss.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from slop_diagnostics import WORD_RE
from substack_showcase_prep import lint_md_detailed, verify_markdown_section

NLI_REPO = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_REV = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"

FENCED_CODE_RE = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)
MD_LINK_TARGET_RE = re.compile(r"(\]\()((?:https?://|mailto:)[^\s()]+(?:\([^\s()]*\)[^\s()]*)*)(\))")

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
ASCII_EMDASH_RE = re.compile(r"(?<!-)\s--\s(?!-)")

# Anchor extraction: numbers (excluding single-digit list markers 1..9) + technical acronyms/model IDs
NUM_ANCHOR_RE = re.compile(r"\b(?:\d{2,}(?:[.,:/-]\d+)*%?|\d+[.,]\d+%?|\d+%|\$\d+(?:[.,]\d+)*)\b")
TECH_ID_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9-]*\d[A-Za-z0-9.-]*|[A-Z]{3,8})\b")
IGNORE_ACRONYMS = {"ELI", "ELI5", "URL", "URLS", "THE", "AND", "FOR", "NOT", "ALL", "BUT", "ARE", "YOU", "WHY", "HOW"}


def mask_markdown(md: str) -> tuple[str, dict[str, str], dict[str, str]]:
    code_map: dict[str, str] = {}
    url_to_tok: dict[str, str] = {}
    tok_to_url: dict[str, str] = {}

    def _sub_code(m: re.Match) -> str:
        tok = f"[[CODE_BLOCK_{len(code_map) + 1}]]"
        code_map[tok] = m.group(1)
        return tok

    t = FENCED_CODE_RE.sub(_sub_code, md)

    def _sub_link(m: re.Match) -> str:
        pre, url, post = m.group(1), m.group(2), m.group(3)
        if url not in url_to_tok:
            utok = f"https://u.gadsby/{len(url_to_tok) + 1}"
            url_to_tok[url] = utok
            tok_to_url[utok] = url
        return f"{pre}{url_to_tok[url]}{post}"

    t = MD_LINK_TARGET_RE.sub(_sub_link, t)
    return t, tok_to_url, code_map


def unmask_markdown(md: str, tok_to_url: dict[str, str], code_map: dict[str, str]) -> str:
    t = md
    for utok in sorted(tok_to_url.keys(), key=len, reverse=True):
        t = t.replace(utok, tok_to_url[utok])
    for ctok in sorted(code_map.keys(), key=len, reverse=True):
        t = t.replace(ctok, code_map[ctok])
    return t


def reattach_verbatim_anchor_links(orig_md: str, cand_md: str) -> str:
    """If an original `[anchor](url)` lost its hyperlink wrapper but `anchor` (>=10 chars) appears
    verbatim and uniquely (`count == 1`) as unlinked prose in `cand_md`, restore `[anchor](url)`.
    """
    orig_links = re.findall(r"\[([^\]]{10,})\]\(((?:https?://|mailto:)[^)\s]+)\)", orig_md)
    present_urls = set(re.findall(r"\]\(((?:https?://|mailto:)[^)\s]+)\)", cand_md))
    out = cand_md
    for anchor, url in orig_links:
        if url in present_urls:
            continue
        clean_anch = anchor.strip("*_ ")
        if len(clean_anch) < 10:
            continue
        # Match `clean_anch` only when NOT already inside `[...]`
        pat = re.compile(r"(?<!\[)" + re.escape(clean_anch) + r"(?!\])")
        if len(pat.findall(out)) == 1:
            out = pat.sub(f"[{clean_anch}]({url})", out, count=1)
            present_urls.add(url)
    return out


def has_structural_template(md: str) -> bool:
    return any(tag in md for tag in TEMPLATE_MARKERS)


def has_bold_bullet_wall(md: str) -> bool:
    return len(BOLD_BULLET_RE.findall(md)) >= 2


def count_ascii_emdashes(md: str) -> int:
    # Exclude horizontal rules `---` and code blocks
    no_code = FENCED_CODE_RE.sub("", md)
    return len(ASCII_EMDASH_RE.findall(no_code))


def classify_section_route(masked_md: str) -> dict:
    diag = lint_md_detailed(masked_md)
    w = max(1, len(masked_md.split()))
    tmpl = has_structural_template(masked_md)
    bbul = has_bold_bullet_wall(masked_md)
    ascii_dashes = count_ascii_emdashes(masked_md)
    tells = diag["deslopper_total"]
    errs = diag["deslopper_errors"]
    ings = diag["trailing_ing_count"]
    rate = 1000.0 * (tells + ings) / w

    if tells == 0 and ings == 0 and not tmpl and not bbul and ascii_dashes == 0:
        route = "passthrough"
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
        "has_template": tmpl,
        "has_bold_bullets": bbul,
        "diag": diag,
    }


def split_cohesive_chunks(masked_md: str, target_max_words: int = 230) -> list[str]:
    """Splits non-template multi-paragraph Markdown into cohesive ~150-240w blocks, keeping headings attached."""
    raw_blocks = [b.strip() for b in re.split(r"\n{2,}", masked_md.strip()) if b.strip()]
    if len(raw_blocks) <= 2 or len(masked_md.split()) <= target_max_words + 40:
        return [masked_md.strip()]

    # Attach standalone headings or horizontal rules to the following paragraph
    merged_blocks: list[str] = []
    carry = ""
    for b in raw_blocks:
        is_hdr_or_hr = b.startswith("#") or b == "---" or (len(b.split()) <= 8 and not b.endswith((".", "!", "?")))
        if is_hdr_or_hr:
            carry = (carry + "\n\n" + b).strip() if carry else b
        else:
            if carry:
                merged_blocks.append(carry + "\n\n" + b)
                carry = ""
            else:
                merged_blocks.append(b)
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
        # Avoid leaving a tiny <55w orphan tail chunk; merge into previous if combined <= 310w
        if chunks and cur_w < 55 and (len(chunks[-1].split()) + cur_w <= 310):
            chunks[-1] = chunks[-1] + "\n\n" + "\n\n".join(cur)
        else:
            chunks.append("\n\n".join(cur))
    return chunks


def strip_md_to_plain_paras(md: str, drop_redundant_eli5: bool = False) -> list[str]:
    no_code = FENCED_CODE_RE.sub("", md)
    paras = []
    has_detail = "**Detail:**" in md or "**Detail**:" in md
    for b in re.split(r"\n{2,}", no_code.strip()):
        b = b.strip()
        if not b or b == "---" or b.startswith("#"):
            continue
        b_clean_lead = b.lstrip("*_ ")
        if drop_redundant_eli5 and has_detail and b_clean_lead.startswith("ELI5:"):
            continue
        if b_clean_lead.startswith(("Source:", "Sources:", "Image credit:", "Release |", "Research |")) and len(b.split()) <= 22:
            continue
        # Drop purely parenthetical link citations `([Carbon-X model card](https://...))` before unwrapping grammatical inline links
        p = re.sub(r"\(\s*\[[^\]]+\]\([^)]+\)(?:\s*[;,]\s*\[[^\]]+\]\([^)]+\))*\s*\)", "", b)
        p = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", p)
        p = re.sub(r"^#{1,6}\s+", "", p, flags=re.MULTILINE)
        p = p.replace("***", "").replace("**", "").replace("*", "").replace("`", "")
        p = re.sub(r"^(?:Detail|ELI5|Research Impact|Product Impact)\s*:\s*", "", p, flags=re.IGNORECASE)
        p = " ".join(p.split())
        if len(p.split()) >= 11:
            paras.append(p)
    return paras


def extract_anchors(md: str) -> tuple[set[str], set[str]]:
    paras = strip_md_to_plain_paras(md, drop_redundant_eli5=True)
    joined = "\n".join(paras)
    nums = {n.lstrip("$") for n in NUM_ANCHOR_RE.findall(joined)}
    techs = {t for t in TECH_ID_RE.findall(joined) if t.upper() not in IGNORE_ACRONYMS}
    return nums, techs


def anchor_recall_score(orig_md: str, cand_md: str) -> dict:
    orig_nums, orig_techs = extract_anchors(orig_md)
    cand_plain = "\n".join(strip_md_to_plain_paras(cand_md, drop_redundant_eli5=False))
    cand_low = cand_plain.lower()

    kept_nums = sum(1 for n in orig_nums if n.lower() in cand_low or n.replace(",", "") in cand_low.replace(",", ""))
    kept_techs = sum(1 for t in orig_techs if t.lower() in cand_low)
    tot = len(orig_nums) + len(orig_techs)
    rec = 1.0 if tot == 0 else (kept_nums + kept_techs) / tot
    missing = [n for n in sorted(orig_nums) if n.lower() not in cand_low and n.replace(",", "") not in cand_low.replace(",", "")]
    missing += [t for t in sorted(orig_techs) if t.lower() not in cand_low]
    return {
        "anchor_recall": round(rec, 4),
        "total_anchors": tot,
        "missing_anchors": missing[:8],
    }


def _word_set(s: str) -> set[str]:
    return {w.lower() for w in WORD_RE.findall(s) if len(w) >= 3}


def _build_windows(paras: list[str], max_words: int = 190) -> list[str]:
    if not paras:
        return [""]
    wins = list(paras)
    for i in range(len(paras) - 1):
        comb = paras[i] + " " + paras[i + 1]
        if len(comb.split()) <= max_words:
            wins.append(comb)
    if len(" ".join(paras).split()) <= max_words + 30:
        wins.append(" ".join(paras))
    # Deduplicate preserving order
    seen = set()
    out = []
    for w in wins:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


class DebertaNliValidator:
    """Paragraph- & lexical-window bidirectional NLI validator (catches dropped sections and polarity/modifier flips)."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        snap = (
            Path.home()
            / ".cache/huggingface/hub"
            / ("models--" + NLI_REPO.replace("/", "--"))
            / "snapshots"
            / NLI_REV
        )
        src = str(snap) if snap.is_dir() else NLI_REPO
        self.tok = AutoTokenizer.from_pretrained(src, local_files_only=snap.is_dir())
        self.clf = AutoModelForSequenceClassification.from_pretrained(src, local_files_only=snap.is_dir()).to(device).eval()

    @torch.inference_mode()
    def _batch_probs(self, pairs: list[tuple[str, str]], bs: int = 24) -> list[tuple[float, float, float]]:
        if not pairs:
            return []
        out: list[tuple[float, float, float]] = []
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
                # id2label: {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
                out.append((row[0], row[1], row[2]))
        return out

    @torch.inference_mode()
    def score_pair(self, orig_md: str, cand_md: str) -> dict:
        orig_req = [p for p in strip_md_to_plain_paras(orig_md, drop_redundant_eli5=True) if len(p.split()) >= 9]
        orig_all = strip_md_to_plain_paras(orig_md, drop_redundant_eli5=False)
        cand_paras = [p for p in strip_md_to_plain_paras(cand_md, drop_redundant_eli5=False) if len(p.split()) >= 7]

        if not cand_paras:
            return {"fwd_mean": 0.0, "fwd_min": 0.0, "rev_mean": 0.0, "max_contra": 1.0, "composite": 0.0}
        if not orig_req:
            orig_req = orig_all or cand_paras

        cand_wins = _build_windows(cand_paras, max_words=200)
        orig_wins = _build_windows(orig_all or orig_req, max_words=200)

        # 1. Forward recall: every required original paragraph must be entailed by some candidate window
        fwd_pairs = [(cw, op) for op in orig_req for cw in cand_wins]
        fwd_probs = self._batch_probs(fwd_pairs)
        ncw = len(cand_wins)
        fwd_entails = []
        for idx in range(len(orig_req)):
            sl = fwd_probs[idx * ncw : (idx + 1) * ncw]
            fwd_entails.append(max(r[0] for r in sl))

        # 2. Reverse precision + lexical-match contradiction check:
        #    Split candidate paragraphs into individual sentences/claims (>=7 words) to catch single-sentence polarity flips!
        cand_claims = []
        for cp in cand_paras:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cp) if len(s.split()) >= 7]
            cand_claims.extend(sents if sents else [cp])

        rev_pairs = []
        claim_meta = []
        orig_win_sets = [(ow, _word_set(ow)) for ow in orig_wins]
        for cl in cand_claims:
            cl_set = _word_set(cl)
            best_ow = max(orig_win_sets, key=lambda x: len(cl_set & x[1]) / max(1, len(cl_set)))[0]
            start_i = len(rev_pairs)
            for ow in orig_wins:
                rev_pairs.append((ow, cl))
            rev_pairs.append((best_ow, cl))
            claim_meta.append((start_i, len(orig_wins)))

        rev_probs = self._batch_probs(rev_pairs)
        rev_entails = []
        lex_contras = []
        for start_i, n_ow in claim_meta:
            win_sl = rev_probs[start_i : start_i + n_ow]
            lex_p = rev_probs[start_i + n_ow]
            best_win_ent = max(r[0] for r in win_sl)
            rev_entails.append(best_win_ent)
            # Only penalize contradiction when no original window supports the claim (best_win_ent < 0.45)
            eff_contra = lex_p[2] if best_win_ent < 0.45 else min(lex_p[2], min(r[2] for r in win_sl))
            lex_contras.append(eff_contra)

        fwd_mean = sum(fwd_entails) / len(fwd_entails)
        fwd_min = min(fwd_entails)
        rev_mean = sum(rev_entails) / len(rev_entails)
        max_contra = max(lex_contras) if lex_contras else 0.0
        anch = anchor_recall_score(orig_md, cand_md)

        composite = (
            0.35 * fwd_mean
            + 0.25 * fwd_min
            + 0.25 * rev_mean
            + 0.15 * anch["anchor_recall"]
            - 0.45 * max(0.0, max_contra - 0.25)
        )
        return {
            "fwd_mean": round(fwd_mean, 4),
            "fwd_min": round(fwd_min, 4),
            "rev_mean": round(rev_mean, 4),
            "max_contra": round(max_contra, 4),
            "anchor_recall": anch["anchor_recall"],
            "missing_anchors": anch["missing_anchors"],
            "composite": round(composite, 4),
        }
