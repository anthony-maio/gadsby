"""Deterministic prose-hygiene tripwires for clean human rewrites.

Catches surface/style artifacts that slip past local_checks and NLI:
  - missing space after sentence punctuation (e.g. "bulky.I")
  - lowercase passage start (e.g. "very easy setup...")
  - excessive repetition of generic praise/filler adjectives (e.g. "great" 3+ times)
    unless already repeated as often in the original
  - repeated consecutive words ("the the")
  - unbalanced double quotes or parentheses
"""

import collections
import re

MISSING_SPACE = re.compile(r"[a-z][.!?][A-Za-z]")
DUP_WORD = re.compile(r"\b([A-Za-z]+)\s+\1\b", re.IGNORECASE)
GENERIC_FILLERS = {
    "great",
    "good",
    "nice",
    "awesome",
    "amazing",
    "fantastic",
    "wonderful",
    "really",
    "very",
    "pretty",
    "super",
    "totally",
    "definitely",
}
WORDS = re.compile(r"[A-Za-z']+")


def check_hygiene(orig: str, cand: str) -> list[str]:
    fails = []
    s = cand.strip()
    if not s:
        return ["empty"]
    if s[0].islower():
        fails.append("lowercase_start")
    if MISSING_SPACE.search(s):
        fails.append("missing_space_after_punct")
    if DUP_WORD.search(s):
        fails.append("duplicate_adjacent_word")
    if s.count("(") != s.count(")"):
        fails.append("unbalanced_parens")
    if s.count('"') % 2 != 0:
        fails.append("unbalanced_quotes")

    orig_counts = collections.Counter(w.lower() for w in WORDS.findall(orig))
    cand_counts = collections.Counter(w.lower() for w in WORDS.findall(s))
    for w in GENERIC_FILLERS:
        c = cand_counts[w]
        o = orig_counts[w]
        if c >= 3 and c > max(2, o):
            fails.append(f"repeated_filler:{w}({c})")
    return fails
