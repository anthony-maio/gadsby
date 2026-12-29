"""Weak edit-operation labels from Unicode lexical alignment."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

ALIGNMENT_METHOD = "weak_lexical_alignment_v1"
_TOKEN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def weak_edit_spans(reference: str, text: str) -> list[dict]:
    """Label exact surviving tokens human and edits assisted, not true authorship.

    Spaces between different regions belong to the edited region. Leading and
    trailing spaces follow the nearest token. Deletions have no output interval.
    """
    if not isinstance(reference, str) or not isinstance(text, str):
        raise ValueError("weak lexical alignment requires string inputs")  # noqa: TRY004
    if not text:
        return []
    original = [match.group() for match in _TOKEN.finditer(reference)]
    output = list(_TOKEN.finditer(text))
    if not output:
        return [{
            "start": 0, "end": len(text),
            "label": "human" if text == reference else "assisted",
            "confidence": 0.6, "method": ALIGNMENT_METHOD,
        }]
    labels = ["assisted"] * len(output)
    matcher = SequenceMatcher(a=original, b=[match.group() for match in output], autojunk=False)
    for operation, _, _, start, end in matcher.get_opcodes():
        if operation == "equal":
            labels[start:end] = ["human"] * (end - start)

    spans: list[dict] = []

    def append(start: int, end: int, label: str) -> None:
        if start == end:
            return
        if spans and spans[-1]["label"] == label:
            spans[-1]["end"] = end
        else:
            spans.append({
                "start": start, "end": end, "label": label,
                "confidence": 0.6, "method": ALIGNMENT_METHOD,
            })

    cursor = 0
    previous_label = labels[0]
    for token, label in zip(output, labels, strict=True):
        gap_label = "assisted" if "assisted" in (previous_label, label) else "human"
        append(cursor, token.start(), gap_label)
        append(token.start(), token.end(), label)
        cursor = token.end()
        previous_label = label
    append(cursor, len(text), labels[-1])
    return spans
