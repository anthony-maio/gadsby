"""Deterministic Slop & Craft Diagnostics for Gadsby Detector Study.

Integrates two complementary lines of Dec 2026 research:
1. `jv-k/deslopper` (MIT License, vendored in `deslopper_presets/`):
   55 deterministic lexical, rhetorical, and punctuation prose tells
   (recommended + aggressive presets; pure Unicode quote-character lint
   `curly-quote` is normalized separately so plain-text corpora aren't
   penalized for typographic encoding).
2. Kasa, Kasa, & Makroo (arXiv:2612.41139, "Deslopper"):
   Domain-independent syntactic & discourse slop signals that persist even
   when vocabulary reading-grade is held fixed:
     - General trailing present-participial `-ing` clauses (`, <verb>ing ...`)
     - Sentence-opening monotony (low variety across determiner/pronoun/clause starts)
     - Clause-introducing colons, semicolons, and em-dashes
     - `rather than` / `instead of` / `not just X, but Y` antithesis frames
     - Nominalization & stacked prepositional `of` density
     - Metronomic sentence-length uniformity (low coefficient of variation)
3. Anti-Dumbing-Down / Register-Collapse Guardrail:
   Explicitly blocks the "kindergarten simplification" shortcut (dropping
   substantive complex vocabulary, shrinking lexical diversity, or injecting
   elementary-school filler words like "great", "nice", "stuff", "things").
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PRESET_DIR = Path(__file__).resolve().parent / "deslopper_presets"

CURLY_APOSTROPHE = "\u2019"
EITHER_APOSTROPHE = "['" + CURLY_APOSTROPHE + "]"

SENT_RE = re.compile(r"\S.*?(?:[.!?]+(?=\s|$)|\Z)", re.DOTALL)
WORD_RE = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?")

# General trailing participial clause: comma + optional adverb + present participle verb
# Exclude common non-participial -ing nouns/prepositions after commas.
NON_PARTICIPLE_ING = {
    "during", "including", "according", "following", "regarding", "concerning",
    "depending", "considering", "assuming", "given", "nothing", "something",
    "everything", "anything", "morning", "evening", "spring", "building",
    "funding", "housing", "clothing", "cooking", "dining", "timing", "meaning",
    "feeling", "setting", "writing", "reading", "training", "learning", "warning",
}
TRAILING_ING_RE = re.compile(
    r",\s+(?:(?:thereby|thus|ultimately|effectively|simultaneously|often|quietly|"
    r"effortlessly|instantly|immediately|further|again|always|easily|subtly)\s+)?([a-z]{3,}ing)\b"
    r"([^.!?;]{3,80})",
    re.IGNORECASE,
)

RATHER_THAN_RE = re.compile(
    r"\b(?:rather than|instead of|not (?:just|merely|only|simply)\b)",
    re.IGNORECASE,
)

NOMINALIZATION_RE = re.compile(
    r"\b[a-z]{4,}(?:tion|sion|ment|ness|ity|ance|ence)s?\b",
    re.IGNORECASE,
)

STACKED_OF_RE = re.compile(
    r"\b(?:of|for|in)\s+(?:the\s+|a\s+|an\s+|its\s+|their\s+)?[a-z-]+\s+of\b",
    re.IGNORECASE,
)

COLON_CLAUSE_RE = re.compile(r":\s+[a-zA-Z]")

ELEMENTARY_CRUTCHES = {
    "great", "nice", "good", "bad", "stuff", "things", "thing",
    "really", "very", "super", "awesome", "totally", "cool", "pretty",
    "lots", "kinda", "sorta", "gonna", "wanna",
}

DETERMINERS = {"the", "a", "an"}
DEMONSTRATIVES = {"this", "these", "that", "those"}
PRONOUNS = {"it", "its", "they", "their", "them", "we", "our", "he", "his", "she", "her", "i", "my", "you", "your"}
COORDINATORS = {"but", "and", "yet", "so", "or", "nor"}
SUBORDINATORS_PREPS = {
    "while", "although", "though", "because", "since", "if", "when", "whenever",
    "where", "whereas", "unless", "until", "after", "before", "once", "as",
    "in", "on", "at", "for", "by", "with", "without", "from", "through",
    "across", "under", "over", "despite", "beyond", "amid", "among", "between",
}
TRANSITION_ADVERBS = {
    "moreover", "furthermore", "additionally", "however", "nevertheless",
    "consequently", "therefore", "thus", "meanwhile", "ultimately", "overall",
    "importantly", "notably", "interestingly", "crucially", "plus", "instead",
    "sometimes", "often", "today", "now", "here", "there",
}


def _widen_apostrophes(pattern: str) -> str:
    out = []
    i, n = 0, len(pattern)
    class_start = None
    negated = has_apostrophe = False
    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            esc = pattern[i : i + 2]
            if esc == "\\'" and class_start is None:
                out.append(EITHER_APOSTROPHE)
            else:
                has_apostrophe |= esc == "\\'"
                out.append(esc)
            i += 2
            continue
        if class_start is not None:
            has_apostrophe |= ch == "'"
            out.append(ch)
            if ch == "]":
                if has_apostrophe:
                    cls = "".join(out[class_start:])
                    del out[class_start:]
                    if negated:
                        out.append("(?:(?!" + CURLY_APOSTROPHE + ")" + cls + ")")
                    else:
                        out.append("(?:" + cls + "|" + CURLY_APOSTROPHE + ")")
                class_start = None
            i += 1
            continue
        if ch == "[":
            j = i + 1
            negated = j < n and pattern[j] == "^"
            if negated:
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            class_start, has_apostrophe = len(out), False
            out.append(pattern[i:j])
            i = j
            continue
        out.append(EITHER_APOSTROPHE if ch == "'" else ch)
        i += 1
    return "".join(out)


@dataclass(frozen=True)
class TellHit:
    name: str
    tier: str
    start: int
    end: int
    matched: str
    message: str


def _load_compiled_tells(include_typography: bool = False):
    merged: Dict[str, dict] = {}
    for fname in ("recommended.json", "aggressive.json"):
        data = json.loads((PRESET_DIR / fname).read_text(encoding="utf-8"))
        for t in data["tells"]:
            key = f"{t['name']}@{t.get('phase', 'post-entity')}"
            merged[key] = dict(t)

    compiled = []
    for raw in merged.values():
        name = raw["name"]
        if not include_typography and name in {"curly-quote", "nbsp", "bold-bullet-lead", "numbered-lead-in", "boldface-overuse"}:
            continue
        if raw.get("kind", "regex") != "regex":
            continue
        flags = re.IGNORECASE if "i" in raw.get("flags", "") else 0
        if "words" in raw:
            pat = r"\b(?:" + "|".join(raw["words"]) + r")\b"
        else:
            pat = raw["pattern"]
        rx = re.compile(_widen_apostrophes(pat), flags)
        compiled.append((name, raw["tier"], raw.get("scope", "all"), raw["message"], rx))
    return compiled


COMPILED_TELLS = _load_compiled_tells(include_typography=False)


def normalize_typography(text: str) -> str:
    return (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u00a0", " ")
    )


def split_sents(text: str) -> List[str]:
    clean = " ".join(text.strip().split())
    return [m.group().strip() for m in SENT_RE.finditer(clean) if m.group().strip()]


def _opening_signature(sent: str) -> str:
    toks = WORD_RE.findall(sent)
    if not toks:
        return "other"
    w0 = toks[0].lower()
    w1 = toks[1].lower() if len(toks) > 1 else ""
    if sent.lstrip().startswith(('"', "\u201c", "'")):
        return "quote_open"
    if w0 in COORDINATORS:
        return f"coord:{w0}"
    if w0 in TRANSITION_ADVERBS or (w0.endswith("ly") and len(w0) > 4 and "," in sent[: len(w0) + 4]):
        return "adverb_open"
    if w0 in SUBORDINATORS_PREPS:
        return "subord_prep"
    if w0 in DEMONSTRATIVES:
        return "demonstrative"
    if w0 in PRONOUNS:
        return f"pronoun:{w0}"
    if w0 in DETERMINERS:
        if w1.endswith("ing"):
            return "det_gerund"
        return "det_np"
    if w0.endswith("ing") and len(w0) > 4:
        return "gerund_open"
    if toks[0][0].isupper() and w0 not in DETERMINERS | DEMONSTRATIVES | PRONOUNS | SUBORDINATORS_PREPS | COORDINATORS:
        return "proper_or_bare_noun"
    return "other"


def moving_average_ttr(words: List[str], window: int = 40) -> float:
    low = [w.lower() for w in words]
    if not low:
        return 0.0
    if len(low) <= window:
        return len(set(low)) / len(low)
    vals = [len(set(low[i : i + window])) / window for i in range(len(low) - window + 1)]
    return sum(vals) / len(vals)


def analyze_passage(text: str) -> dict:
    clean = " ".join(text.strip().split())
    words = WORD_RE.findall(clean)
    n_words = max(1, len(words))
    sents = split_sents(clean)
    n_sents = max(1, len(sents))

    # 1. Deslopper deterministic prose tells
    hits: List[TellHit] = []
    for name, tier, scope, msg, rx in COMPILED_TELLS:
        for m in rx.finditer(clean):
            hits.append(TellHit(name, tier, m.start(), m.end(), m.group(0), msg))
            if scope == "first":
                break
    hits.sort(key=lambda h: (h.start, h.name))

    # 2. General trailing -ing participial clauses (Kasa et al. / Reinhart et al.)
    trailing_ings = []
    for m in TRAILING_ING_RE.finditer(clean):
        verb = m.group(1).lower()
        if verb not in NON_PARTICIPLE_ING:
            trailing_ings.append(m.group(0).strip())

    # 3. Sentence-opening diversity & rhythm (Kasa et al. Fig. 9)
    sigs = [_opening_signature(s) for s in sents]
    first_words = [WORD_RE.findall(s)[0].lower() for s in sents if WORD_RE.findall(s)]
    fw_counts = Counter(first_words)
    repeated_fw = {k: v for k, v in fw_counts.items() if v >= 3 or (n_sents >= 4 and v / n_sents >= 0.5)}
    opening_diversity = len(set(sigs)) / n_sents

    sent_lens = [len(WORD_RE.findall(s)) for s in sents]
    mean_slen = sum(sent_lens) / n_sents
    if n_sents > 1 and mean_slen > 0:
        var_slen = sum((x - mean_slen) ** 2 for x in sent_lens) / n_sents
        rhythm_cv = math.sqrt(var_slen) / mean_slen
    else:
        rhythm_cv = 0.0

    # 4. Syntactic bloat & punctuation cues
    em_dashes = clean.count("\u2014") + clean.count(" -- ") + clean.count(" \u2013 ")
    semicolons = clean.count(";")
    colon_clauses = len(COLON_CLAUSE_RE.findall(clean))
    rather_thans = [m.group(0) for m in RATHER_THAN_RE.finditer(clean)]
    nominalizations = [m.group(0) for m in NOMINALIZATION_RE.finditer(clean)]
    stacked_ofs = [m.group(0) for m in STACKED_OF_RE.finditer(clean)]

    # 5. Lexical sophistication & register metrics
    avg_word_len = sum(len(w.replace("'", "").replace("\u2019", "")) for w in words) / n_words
    complex_words = [w for w in words if len(w.replace("'", "").replace("\u2019", "")) >= 8]
    pct_complex = 100.0 * len(complex_words) / n_words
    mattr40 = moving_average_ttr(words, window=40)
    crutch_words = [w.lower() for w in words if w.lower() in ELEMENTARY_CRUTCHES]

    # Composite interpretable slop findings summary for editor prompts
    syntactic_flags = []
    if trailing_ings:
        syntactic_flags.append(
            f"trailing_ing_clauses ({len(trailing_ings)}): "
            + "; ".join(repr(x[:55]) for x in trailing_ings)
        )
    if opening_diversity < 0.55 or repeated_fw:
        syntactic_flags.append(
            f"monotonous_sentence_openings (diversity={opening_diversity:.2f}, "
            f"signatures={sigs}, repeated_first_words={repeated_fw})"
        )
    if rhythm_cv < 0.24 and n_sents >= 4:
        syntactic_flags.append(
            f"metronomic_sentence_lengths (CV={rhythm_cv:.2f}, lengths={sent_lens}; "
            f"vary cadence by mixing shorter direct sentences with fuller complex ones)"
        )
    if len(nominalizations) / n_words > 0.065 or len(stacked_ofs) >= 2:
        syntactic_flags.append(
            f"nominalization_bloat ({len(nominalizations)} abstract -tion/-ment/-ity nouns, "
            f"{len(stacked_ofs)} stacked prepositional chains: unpack into concrete subjects & active verbs)"
        )
    if em_dashes >= 2 or semicolons >= 2 or colon_clauses >= 1:
        syntactic_flags.append(
            f"llm_punctuation_overuse (em_dashes={em_dashes}, semicolons={semicolons}, colon_clauses={colon_clauses})"
        )

    error_hits = [h for h in hits if h.tier == "error"]
    warn_hits = [h for h in hits if h.tier == "warn"]

    return {
        "n_words": len(words),
        "n_sents": len(sents),
        "sent_lengths": sent_lens,
        "rhythm_cv": round(rhythm_cv, 3),
        "opening_diversity": round(opening_diversity, 3),
        "opening_signatures": sigs,
        "repeated_first_words": repeated_fw,
        "deslopper_total": len(hits),
        "deslopper_errors": len(error_hits),
        "deslopper_warns": len(warn_hits),
        "deslopper_hits": [asdict(h) for h in hits],
        "trailing_ing_count": len(trailing_ings),
        "trailing_ing_examples": trailing_ings,
        "em_dashes": em_dashes,
        "semicolons": semicolons,
        "colon_clauses": colon_clauses,
        "antithesis_count": len(rather_thans),
        "nominalization_count": len(nominalizations),
        "nominalization_per_100w": round(100.0 * len(nominalizations) / n_words, 2),
        "stacked_of_count": len(stacked_ofs),
        "avg_word_len": round(avg_word_len, 3),
        "pct_complex_8ch": round(pct_complex, 2),
        "mattr40": round(mattr40, 3),
        "crutch_count": len(crutch_words),
        "crutch_per_100w": round(100.0 * len(crutch_words) / n_words, 2),
        "syntactic_flags": syntactic_flags,
    }


def format_diagnostics_for_editor(diag: dict) -> str:
    lines = []
    if diag["deslopper_hits"]:
        lines.append("Flagged deterministic AI prose tells (remove or rephrase naturally):")
        for h in diag["deslopper_hits"]:
            lines.append(f"  - [{h['tier'].upper()}] {h['name']}: {h['matched']!r} -> {h['message']}")
    else:
        lines.append("Flagged deterministic AI prose tells: none.")

    if diag["syntactic_flags"]:
        lines.append("Flagged syntactic & discourse slop patterns (Kasa et al. stylometry):")
        for sf in diag["syntactic_flags"]:
            lines.append(f"  - {sf}")
    else:
        lines.append("Flagged syntactic & discourse slop patterns: none.")
    return "\n".join(lines)


def check_craft_guardrail(orig_text: str, new_text: str) -> Tuple[bool, List[str], dict]:
    """Deterministic anti-dumbing-down & slop-reduction gate.

    Ensures a candidate rewrite:
      1. Eliminates error-tier AI tells and strictly reduces total slop cues;
      2. Does NOT dumb down register (no crash in substantive complex words,
         average word length, or MATTR40 lexical richness, and no surge in
         elementary-school filler crutches like 'great', 'nice', 'stuff', 'things').
    """
    d_orig = analyze_passage(orig_text)
    d_new = analyze_passage(new_text)
    reasons: List[str] = []

    # Collect matched slop tokens in original so removing AI buzzwords isn't penalized
    slop_tokens_orig = {
        w.lower()
        for h in d_orig["deslopper_hits"]
        for w in WORD_RE.findall(h["matched"])
        if len(w) >= 8
    }
    orig_words = WORD_RE.findall(orig_text)
    new_words = WORD_RE.findall(new_text)
    orig_substantive_8 = [
        w for w in orig_words
        if len(w.replace("'", "").replace("\u2019", "")) >= 8 and w.lower() not in slop_tokens_orig
    ]
    new_8 = [
        w for w in new_words
        if len(w.replace("'", "").replace("\u2019", "")) >= 8
    ]
    orig_sub8_rate = 100.0 * len(orig_substantive_8) / max(1, len(orig_words))
    new_8_rate = 100.0 * len(new_8) / max(1, len(new_words))

    wlen_delta = d_new["avg_word_len"] - d_orig["avg_word_len"]
    mattr_delta = d_new["mattr40"] - d_orig["mattr40"]
    crutch_added = d_new["crutch_count"] - d_orig["crutch_count"]

    if d_new["deslopper_errors"] > 0:
        reasons.append(f"still_has_error_tells({d_new['deslopper_errors']})")
    if d_orig["deslopper_total"] > 0 and d_new["deslopper_total"] >= d_orig["deslopper_total"] and d_new["deslopper_total"] > 1:
        reasons.append(f"did_not_reduce_tells({d_orig['deslopper_total']}->{d_new['deslopper_total']})")
    if d_new["trailing_ing_count"] > max(0, d_orig["trailing_ing_count"] - 1) and d_new["trailing_ing_count"] >= 2:
        reasons.append(f"excess_trailing_ing({d_new['trailing_ing_count']})")

    # Anti-dumbing-down thresholds (calibrated against sft17b_v2's -0.63 wlen & -7.9pp >=8ch collapse)
    if wlen_delta < -0.40:
        reasons.append(f"word_length_collapse({d_orig['avg_word_len']:.2f}->{d_new['avg_word_len']:.2f})")
    if orig_sub8_rate >= 12.0 and new_8_rate < orig_sub8_rate * 0.68:
        reasons.append(f"complex_vocab_collapse(substantive_orig={orig_sub8_rate:.1f}%->new={new_8_rate:.1f}%)")
    if mattr_delta < -0.065:
        reasons.append(f"lexical_diversity_drop({d_orig['mattr40']:.3f}->{d_new['mattr40']:.3f})")
    if crutch_added >= 2 and d_new["crutch_per_100w"] > 3.0:
        reasons.append(f"elementary_crutch_surge(+{crutch_added} crutches, {d_new['crutch_per_100w']:.1f}/100w)")

    wc_ratio = d_new["n_words"] / max(1, d_orig["n_words"])
    if wc_ratio < 0.75 or wc_ratio > 1.30:
        reasons.append(f"length_drift(ratio={wc_ratio:.2f})")

    comparison = {
        "wlen_delta": round(wlen_delta, 3),
        "orig_substantive_8ch_pct": round(orig_sub8_rate, 2),
        "new_8ch_pct": round(new_8_rate, 2),
        "mattr40_delta": round(mattr_delta, 3),
        "crutch_added": crutch_added,
        "tells_before": d_orig["deslopper_total"],
        "tells_after": d_new["deslopper_total"],
        "trailing_ing_before": d_orig["trailing_ing_count"],
        "trailing_ing_after": d_new["trailing_ing_count"],
        "rhythm_cv_before": d_orig["rhythm_cv"],
        "rhythm_cv_after": d_new["rhythm_cv"],
        "opening_div_before": d_orig["opening_diversity"],
        "opening_div_after": d_new["opening_diversity"],
    }
    return (len(reasons) == 0), reasons, comparison
