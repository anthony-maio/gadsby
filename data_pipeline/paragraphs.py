"""Exact whole-paragraph references, without source or admission authority."""

import hashlib
import re


_SEPARATOR = re.compile(r'\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*')
_INTEGER_FIELDS = ('ordinal', 'char_start', 'char_end', 'byte_start', 'byte_end', 'word_count')


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def paragraph_spans(document: str) -> list[dict]:
    """Describe complete paragraphs while preserving all nonseparator bytes."""
    if not isinstance(document, str):
        raise ValueError('document must be text')
    document_hash = _sha(document)
    spans = []
    start = 0
    byte_cursor = 0
    char_cursor = 0
    for boundary in (*_SEPARATOR.finditer(document), None):
        end = boundary.start() if boundary is not None else len(document)
        paragraph = document[start:end]
        byte_start = byte_cursor + len(document[char_cursor:start].encode('utf-8'))
        byte_end = byte_start + len(paragraph.encode('utf-8'))
        if paragraph.split():
            spans.append(dict(document_sha256=document_hash, ordinal=len(spans),
                              char_start=start, char_end=end,
                              byte_start=byte_start, byte_end=byte_end,
                              paragraph_sha256=_sha(paragraph), word_count=len(paragraph.split())))
        char_cursor, byte_cursor = end, byte_end
        if boundary is not None:
            start = boundary.end()
    return spans


def resolve_paragraph(document: str, reference: dict) -> str:
    """Return a full paragraph only when every supplied reference field agrees."""
    if not isinstance(reference, dict) or any(type(reference.get(key)) is not int for key in _INTEGER_FIELDS):
        raise ValueError('invalid paragraph reference')
    spans = paragraph_spans(document)
    ordinal = reference['ordinal']
    if not 0 <= ordinal < len(spans) or reference != spans[ordinal]:
        raise ValueError('reference does not identify a complete paragraph')
    return document[reference['char_start']:reference['char_end']]


def paired_paragraph_references(source_document: str, input_document: str) -> list[dict]:
    """Project positional candidates; quality, provenance and roles stay unknown."""
    targets = paragraph_spans(source_document)
    inputs = paragraph_spans(input_document)
    if len(targets) != len(inputs):
        raise ValueError('complete paragraph counts differ')
    pairs = []
    for target, given in zip(targets, inputs):
        if not all(50 <= ref['word_count'] <= 160 for ref in (target, given)):
            continue
        target_text = source_document[target['char_start']:target['char_end']]
        input_text = input_document[given['char_start']:given['char_end']]
        if ' '.join(target_text.split()).casefold() == ' '.join(input_text.split()).casefold():
            continue
        pairs.append(dict(source_document_sha256=target['document_sha256'],
                          input_document_sha256=given['document_sha256'],
                          ordinal=target['ordinal'], target=target, input=given))
    return pairs
