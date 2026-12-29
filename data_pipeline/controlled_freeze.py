"""Pure compilation of a fully reviewed controlled panel for qualification.

The caller authenticates raw authoring and review bytes and their lineage.
Compilation confers no qualification, adoption, admission, or training authority.
"""
import copy
import hashlib
import re

from data_pipeline.controlled_panel import validate_controlled_authoring


_MODELS = {'a': 'gpt-6-sol', 'b': 'gpt-6.1-sol'}
_INTENT = {'expected_preserved', 'category', 'explicit_order_preserved',
           'intended_change', 'evidence'}
_ROLE = {'id', 'group_id', 'source_sha256', 'candidate_sha256', 'role'}
_REVIEW = {'review_id', 'verdict', 'source_clear', 'candidate_clear',
           'substantial_rewording', 'atomic_change_count', 'change_categories', 'evidence'}


def _need(condition):
    if not condition:
        raise ValueError('CONTROLLED_FREEZE_REFUSED')


def _exact(value, keys):
    _need(type(value) is dict and set(value) == set(keys))


def _text(value, *, words=None, ascii_only=False):
    _need(type(value) is str and bool(value.strip()))
    if ascii_only:
        _need(value.isascii())
    if words is not None:
        _need(words[0] <= len(value.split()) <= words[1])


def _hash(value):
    _need(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None)


def _digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _same_typed(actual, expected):
    """Reject bool/int substitutions as well as extra or missing nested fields."""
    _need(type(actual) is type(expected))
    if type(expected) is dict:
        _exact(actual, expected)
        for key, value in expected.items():
            _same_typed(actual[key], value)
    elif type(expected) is list:
        _need(len(actual) == len(expected))
        for left, right in zip(actual, expected):
            _same_typed(left, right)
    else:
        _need(actual == expected)


def _lineage(value):
    _exact(value, {'authoring_sha256', 'helper_sha256', 'blind_receipt_sha256', 'reviewers'})
    for field in ('authoring_sha256', 'helper_sha256', 'blind_receipt_sha256'):
        _hash(value[field])
    _exact(value['reviewers'], _MODELS)
    for reviewer, model in _MODELS.items():
        row = value['reviewers'][reviewer]
        _exact(row, {'reviewer_kind', 'reviewer_model', 'packet_sha256',
                     'mapping_sha256', 'review_sha256'})
        _need(row['reviewer_kind'] == 'model' and row['reviewer_model'] == model)
        for field in ('packet_sha256', 'mapping_sha256', 'review_sha256'):
            _hash(row[field])


def _review(row, variant):
    _exact(row, _REVIEW)
    _hash(row['review_id'])
    _text(row['evidence'], words=(20, 60), ascii_only=True)
    for field in ('source_clear', 'candidate_clear', 'substantial_rewording'):
        _need(type(row[field]) is bool)
    _need(row['source_clear'] and row['candidate_clear'])
    _need(type(row['atomic_change_count']) is int)
    if variant['expected_preserved']:
        _need(row['verdict'] == 'preserved' and row['substantial_rewording'])
        _need(row['atomic_change_count'] == 0)
        _same_typed(row['change_categories'], [])
    else:
        _need(row['verdict'] == 'changed' and row['atomic_change_count'] == 1)
        _same_typed(row['change_categories'], [variant['category']])


def _summary():
    counts = dict(author_a_agreement=100, author_b_agreement=100,
                  reviewer_agreement=100, triple_agreement=100,
                  faithful_triple_agreement=40, harmful_triple_agreement=60,
                  unresolved_any=0, source_unclear_any=0, candidate_unclear_any=0,
                  reviewer_disagreement=0, not_triple_agreement=0)
    reviewers = {reviewer: dict(reviewer_kind='model', reviewer_model=model,
                               preserved=40, changed=60, unresolved=0,
                               source_clear=100, candidate_clear=100,
                               distinct_source_count=20, close_template_reuse_detected=False,
                               source_set_uncertain=False)
                 for reviewer, model in _MODELS.items()}
    return dict(status='REVIEW_ACCEPTED_PENDING_NOVELTY_AUDIT', review_accepted=True,
                quality_pass_count=100, quality_fail_count=0, source_quality_pass=True,
                group_count=20, pair_count=100, author_intended_faithful=40,
                author_intended_harmful=60, reviewers=reviewers, agreement_counts=counts,
                ground_truth_status='not_established', qualified=False, admitted=False,
                training_authorized=False, model_calls=0)


def compile_reviewed_controlled(authoring, joined_review_bundle, *, existing_roles=()):
    """Return detached ordered qualification artifacts, performing no IO.

    Exact raw-byte authentication and novelty audit remain caller duties. Every
    author pair must have both accepted reviews; none may be dropped or repaired.
    Existing role reservations are read only and never incorporated into outputs.
    """
    author_summary = validate_controlled_authoring(authoring)
    bundle = joined_review_bundle
    _exact(bundle, {'kind', 'summary', 'joined_reviews', 'source_set_assessments',
                    'lineage', 'ground_truth_status', 'qualified', 'admitted',
                    'training_authorized', 'panel_adopted'})
    _need(bundle['kind'] == 'controlled_corrected_review_join_v1')
    _need(bundle['ground_truth_status'] == 'not_established')
    for field in ('qualified', 'admitted', 'training_authorized', 'panel_adopted'):
        _need(bundle[field] is False)
    _lineage(bundle['lineage'])
    _exact(bundle['source_set_assessments'], _MODELS)
    for assessment in bundle['source_set_assessments'].values():
        _exact(assessment, {'distinct_source_count', 'close_template_reuse_detected',
                            'uncertain', 'evidence'})
        _need(type(assessment['distinct_source_count']) is int and
              assessment['distinct_source_count'] == 20)
        _need(assessment['close_template_reuse_detected'] is False and
              assessment['uncertain'] is False)
        _text(assessment['evidence'], ascii_only=True)

    cases = {(group['id'], variant['id']): (group, variant)
             for group in authoring['groups'] for variant in group['variants']}
    rows = bundle['joined_reviews']
    _need(type(rows) is list and len(rows) == 100)
    joined, review_ids = {}, set()
    for row in rows:
        _exact(row, {'group_id', 'variant_id', 'source_sha256', 'candidate_sha256',
                     'author_intent', 'reviews'})
        _text(row['group_id'])
        _text(row['variant_id'])
        key = (row['group_id'], row['variant_id'])
        _need(key in cases and key not in joined)
        group, variant = cases[key]
        for field, text in (('source_sha256', group['source']),
                            ('candidate_sha256', variant['candidate'])):
            _hash(row[field])
            _need(row[field] == _digest(text))
        _same_typed(row['author_intent'], {field: variant[field] for field in _INTENT})
        _exact(row['reviews'], _MODELS)
        for review in row['reviews'].values():
            _review(review, variant)
            _need(review['review_id'] not in review_ids)
            review_ids.add(review['review_id'])
        joined[key] = row
    _need(set(joined) == set(cases))
    _same_typed(bundle['summary'], _summary())

    _need(type(existing_roles) in (list, tuple))
    reserved_ids, reserved_groups, reserved_hashes = set(), set(), set()
    for row in existing_roles:
        _exact(row, _ROLE)
        for field in ('id', 'group_id', 'role'):
            _text(row[field])
        for field in ('source_sha256', 'candidate_sha256'):
            _hash(row[field])
            reserved_hashes.add(row[field])
        reserved_ids.add(row['id'])
        reserved_groups.add(row['group_id'])

    inputs, answers, roles, provenance = [], [], [], []
    for key, (group, variant) in cases.items():
        row = joined[key]
        pair = dict(id=variant['id'], source_sha256=row['source_sha256'],
                    candidate_sha256=row['candidate_sha256'])
        _need(pair['id'] not in reserved_ids and group['id'] not in reserved_groups)
        _need(pair['source_sha256'] not in reserved_hashes and
              pair['candidate_sha256'] not in reserved_hashes)
        inputs.append(dict(id=variant['id'], stage='controlled',
                           source=group['source'], candidate=variant['candidate']))
        answers.append(dict(**pair, group_id=group['id'], category=variant['category'],
                            expected_preserved=variant['expected_preserved'], split='controlled'))
        roles.append(dict(**pair, group_id=group['id'], role='controlled'))
        provenance.append(dict(**pair, group_id=group['id'],
                               **copy.deepcopy(row['author_intent']),
                               reviews=copy.deepcopy(row['reviews'])))
    summary = dict(status='COMPILED_FOR_CONTROLLED_QUALIFICATION_ONLY',
                   group_count=author_summary['group_count'], pair_count=author_summary['pair_count'],
                   faithful_count=author_summary['faithful_count'],
                   harmful_count=author_summary['harmful_count'],
                   ground_truth_status='not_established', qualified=False, admitted=False,
                   panel_adopted=False, training_authorized=False, model_calls=0)
    return dict(input_rows=inputs, answers=answers, roles=roles,
                provenance=provenance, summary=summary)
