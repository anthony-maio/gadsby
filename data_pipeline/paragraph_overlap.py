"""Pure lexical fingerprints and guarded ratios, without identity or clearance."""

import hashlib
import re
import unicodedata


_NORMALIZATION = 'nfkc_casefold_unicode_word_v1'
_KEYS = {'raw_sha256', 'normalized_sha256', 'token_count', 'shingles',
         'normalization', 'unicode_version'}


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def comparison_fingerprint(text: str) -> dict:
    """Build transient comparison material; shingles must never be exported."""
    if not isinstance(text, str):
        raise ValueError('comparison input must be Unicode text')
    tokens = re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())
    return dict(raw_sha256=_sha(text), normalized_sha256=_sha(' '.join(tokens)),
                token_count=len(tokens),
                shingles=frozenset(tuple(tokens[index:index + 5])
                                   for index in range(max(0, len(tokens) - 4))),
                normalization=_NORMALIZATION, unicode_version=unicodedata.unidata_version)


def _validate(fingerprint):
    def need(condition):
        if not condition:
            raise ValueError('invalid or incompatible lexical fingerprint')

    need(isinstance(fingerprint, dict) and set(fingerprint) == _KEYS)
    need(fingerprint['normalization'] == _NORMALIZATION)
    need(fingerprint['unicode_version'] == unicodedata.unidata_version)
    for key in ('raw_sha256', 'normalized_sha256'):
        value = fingerprint[key]
        need(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None)
    count, shingles = fingerprint['token_count'], fingerprint['shingles']
    need(type(count) is int and count >= 0)
    need(isinstance(shingles, frozenset))
    need(len(shingles) <= max(0, count - 4))
    for shingle in shingles:
        need(isinstance(shingle, tuple) and len(shingle) == 5)
        need(all(isinstance(token, str) and re.fullmatch(r'\w+', token) is not None
                 for token in shingle))


def compare_fingerprints(left: dict, right: dict) -> dict:
    """Report integer lexical evidence; unavailable guards never imply clearance.

    Structural checks do not authenticate a supplied fingerprint against text.
    Both sides must meet both guards for any nonexact predicate to qualify.
    """
    _validate(left)
    _validate(right)
    left_count, right_count = left['token_count'], right['token_count']
    left_shingles, right_shingles = left['shingles'], right['shingles']
    left_size, right_size = len(left_shingles), len(right_shingles)
    intersection = len(left_shingles & right_shingles)
    union = left_size + right_size - intersection
    unresolved = []
    for side, count, size in (('left', left_count, left_size), ('right', right_count, right_size)):
        if count < 20:
            unresolved.append(side + '_below_minimum_tokens')
        if size < 16:
            unresolved.append(side + '_below_minimum_unique_shingles')
    evaluable = not unresolved
    return dict(raw_equal=left['raw_sha256'] == right['raw_sha256'],
                normalized_equal=bool(left_count and right_count and
                                      left['normalized_sha256'] == right['normalized_sha256']),
                left_token_count=left_count, right_token_count=right_count,
                left_shingle_count=left_size, right_shingle_count=right_size,
                intersection_size=intersection, union_size=union,
                evaluable=evaluable, unresolved=sorted(unresolved),
                jaccard_qualifies=evaluable and 5 * intersection >= 4 * union,
                left_containment_qualifies=evaluable and 5 * intersection >= 4 * left_size,
                right_containment_qualifies=evaluable and 5 * intersection >= 4 * right_size)
