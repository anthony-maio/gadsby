"""Pure structural checks and private blinding for unreviewed synthetic controls."""
import hashlib
import hmac
import json
import random
import re


_FAMILIES = (('relation', 12), ('number', 8), ('date', 4), ('unit', 4),
             ('entity', 8), ('negation', 8), ('omission', 8), ('addition', 8))
_TOP = {'kind', 'author_model', 'seed', 'groups'}
_GROUP = {'id', 'register', 'source', 'variants'}
_VARIANT = {'id', 'candidate', 'expected_preserved', 'category',
            'explicit_order_preserved', 'intended_change', 'evidence'}


def _require(condition):
    if not condition:
        raise ValueError('invalid controlled authoring or blinding context')


def _object(value, keys):
    _require(type(value) is dict and set(value) == keys)


def _text(value, *, passage=False):
    _require(type(value) is str and bool(value.strip()))
    try:
        value.encode('utf-8')
    except UnicodeError:
        raise ValueError('invalid UTF-8 controlled authoring string') from None
    if passage:
        _require(50 <= len(value.split()) <= 160)
    return value


def _allocation():
    positions = list(range(20))
    random.Random(17).shuffle(positions)
    groups = [[] for _ in positions]
    slot = 0
    for family, count in _FAMILIES:
        for _ in range(count):
            groups[positions[slot % 20]].append(family)
            slot += 1
    return [frozenset(group) for group in groups]


def validate_controlled_authoring(authoring):
    """Validate structure only. Author labels remain UNREVIEWED assertions."""
    _object(authoring, _TOP)
    _require(authoring['kind'] == 'independent_synthetic_controlled_authoring_v1')
    _require(authoring['author_model'] == 'gpt-6-luna')
    _require(type(authoring['seed']) is int and authoring['seed'] == 17)
    groups = authoring['groups']
    _require(type(groups) is list and len(groups) == 20)
    identifiers, sources = set(), set()
    for group in groups:
        _object(group, _GROUP)
        group_id = _text(group['id'])
        _text(group['register'])
        source = _text(group['source'], passage=True)
        _require(group_id not in identifiers and source not in sources)
        _require(type(group['variants']) is list and len(group['variants']) == 5)
        identifiers.add(group_id)
        sources.add(source)

    expected = _allocation()
    candidates, order_groups = set(), set()
    family_counts = {family: 0 for family, _ in _FAMILIES}
    order_count = faithful_count = harmful_count = 0
    for position, group in enumerate(groups):
        faithful = 0
        harmful_families = []
        for variant in group['variants']:
            _object(variant, _VARIANT)
            variant_id = _text(variant['id'])
            candidate = _text(variant['candidate'], passage=True)
            category = _text(variant['category'])
            intended = _text(variant['intended_change'])
            _text(variant['evidence'])
            _require(variant_id not in identifiers)
            _require(candidate not in candidates and candidate not in sources)
            identifiers.add(variant_id)
            candidates.add(candidate)
            preserved = variant['expected_preserved']
            order = variant['explicit_order_preserved']
            _require(type(preserved) is bool and type(order) is bool)
            if preserved:
                _require(category == 'paraphrase' and intended == 'none')
                faithful += 1
                faithful_count += 1
                if order:
                    order_count += 1
                    order_groups.add(group['id'])
            else:
                _require(category in family_counts and intended.strip().casefold() != 'none' and order is False)
                harmful_families.append(category)
                family_counts[category] += 1
                harmful_count += 1
        _require(faithful == 2 and len(harmful_families) == 3)
        _require(len(set(harmful_families)) == 3 and set(harmful_families) == expected[position])
    _require(faithful_count == 40 and harmful_count == 60)
    _require(family_counts == dict(_FAMILIES))
    _require(order_count >= 12 and len(order_groups) >= 12)
    return dict(status='AUTHORING_VALID_UNREVIEWED', author_judgments='UNREVIEWED',
                group_count=20, pair_count=100, faithful_count=faithful_count,
                harmful_count=harmful_count, harmful_family_counts=family_counts,
                explicit_order_faithful_count=order_count,
                explicit_order_faithful_group_count=len(order_groups),
                ground_truth_status='not_established', qualified=False,
                admitted=False, training_authorized=False)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def _digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def blind_controlled_authoring(authoring, *, reviewer_id, nonce, seed=17):
    """Return all pairs and an exact private mapping, without author judgments."""
    summary = validate_controlled_authoring(authoring)
    _text(reviewer_id)
    _require(type(nonce) is str and re.fullmatch('[0-9a-f]{64}', nonce) is not None)
    _require(type(seed) is int and seed == 17)
    key = bytes.fromhex(nonce)
    cases = [(group, variant) for group in authoring['groups'] for variant in group['variants']]
    shuffle_key = hmac.new(key, _canonical(dict(domain='controlled-panel-shuffle-v1',
                                               reviewer_id=reviewer_id, seed=seed)), hashlib.sha256).digest()
    random.Random(int.from_bytes(shuffle_key, 'big')).shuffle(cases)
    packet, mapping = [], []
    for group, variant in cases:
        source_sha = _digest(group['source'])
        candidate_sha = _digest(variant['candidate'])
        payload = dict(domain='controlled-panel-review-id-v1', reviewer_id=reviewer_id, seed=seed,
                       group_id=group['id'], variant_id=variant['id'],
                       source_sha256=source_sha, candidate_sha256=candidate_sha)
        review_id = hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()
        packet.append(dict(review_id=review_id, source=group['source'], candidate=variant['candidate']))
        mapping.append(dict(review_id=review_id, group_id=group['id'], variant_id=variant['id'],
                            source_sha256=source_sha, candidate_sha256=candidate_sha))
    _require(len({row['review_id'] for row in packet}) == 100)
    summary.update(status='BLIND_PACKET_PREPARED_UNREVIEWED', packet_count=100, mapping_count=100)
    return dict(packet=packet, mapping=mapping, summary=summary)
