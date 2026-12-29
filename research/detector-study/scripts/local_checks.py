"""Free local screens run before paying Pangram to score a rewrite.

These are cheap tripwires, not a meaning verifier:
  numbers      every number in the input appears in the rewrite and none are invented
  names        capitalized names (not sentence-initial) mostly survive; few new ones
  length       rewrite is 0.6-1.5x the input's word count
  meta         no assistant talk ("Here is", "The user", "rewritten", "<think>")
  repetition   no sentence repeated, no 4-gram repeated 3+ times
A rewrite that fails is recorded but not scored.
"""
import re, collections

NUM = re.compile(r"\d+(?:[.,]\d+)*")
WORD = re.compile(r"[A-Za-z']+")
META = re.compile(r"(?i)(\b(here is|here's|the user|rewritten|rewrite|as an ai|original text)\b|<think>|polished:)")

def numbers(t):
    return collections.Counter(n.replace(",", "") for n in NUM.findall(t))

def names(t):
    out = set()
    t = re.sub(r"\*\*[^*]+\*\*", " ", t).replace("\u2019", "'")  # drop bold headlines
    for s in re.split(r"(?<=[.!?])\s+", t):
        toks = s.split()
        for w in toks[1:]:
            w = re.sub(r"'s$", "", w.strip(".,;:!?\"'()*"))
            if w[:1].isupper() and w.lower() not in {"i", "i'm", "i've", "i'd", "i'll"}:
                out.add(w)
    return out

def check(inp, out):
    fails = []
    ni, no = numbers(inp), numbers(out)
    if ni - no: fails.append(f"numbers_missing:{sorted(ni - no)}")
    if no - ni: fails.append(f"numbers_added:{sorted(no - ni)}")
    a, b = names(inp), names(out)
    if a and len(a - b) / len(a) > 0.34: fails.append(f"names_missing:{sorted(a - b)}")
    if len(b - a) > 2: fails.append(f"names_added:{sorted(b - a)}")
    ratio = len(out.split()) / max(1, len(inp.split()))
    if not 0.6 <= ratio <= 1.5: fails.append(f"length_ratio:{ratio:.2f}")
    if META.search(out): fails.append("meta_talk")
    sents = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", out) if len(s.split()) > 3]
    if len(sents) != len(set(sents)): fails.append("repeated_sentence")
    w = [x.lower() for x in WORD.findall(out)]
    grams = collections.Counter(tuple(w[i:i+4]) for i in range(len(w) - 3))
    if grams and grams.most_common(1)[0][1] >= 3: fails.append("repeated_4gram")
    if len(out.split()) < 20: fails.append("too_short")
    return fails
