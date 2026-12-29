"""Pure closure bookkeeping over supplied metadata, without admission authority."""

import copy
import re


_FIELDS = {'source_document', 'input_document', 'target_paragraph', 'input_paragraph'}
_CANDIDATE = {'id', 'fields', 'aliases'}
_HISTORICAL = _CANDIDATE | {'group_id', 'split', 'original_split', 'purpose',
                           'exposures', 'rejections', 'counters'}
_HASH = re.compile(r'[0-9a-f]{64}')


def _need(condition):
    if not condition:
        raise ValueError('invalid or conflicting paragraph closure metadata')


def _string(value):
    return isinstance(value, str) and bool(value.strip())


def _hash(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def _validate(record, historical):
    _need(isinstance(record, dict) and set(record) == (_HISTORICAL if historical else _CANDIDATE))
    _need(_string(record['id']))
    fields = record['fields']
    _need(isinstance(fields, dict) and bool(fields) and set(fields) <= _FIELDS)
    if not historical:
        _need(set(fields) == _FIELDS)
    for field in fields.values():
        _need(isinstance(field, dict) and set(field) == {'sha256', 'normalized_sha256'})
        _need(_hash(field['sha256']))
        _need(field['normalized_sha256'] is None or _hash(field['normalized_sha256']))
    _need(isinstance(record['aliases'], list))
    for alias in record['aliases']:
        _need(isinstance(alias, dict) and set(alias) == {'source', 'source_id'})
        _need(all(_string(value) for value in alias.values()))
    if historical:
        _need(all(_string(record[key]) for key in ('group_id', 'split', 'original_split', 'purpose')))
        for key in ('exposures', 'rejections'):
            _need(isinstance(record[key], list) and all(_string(value) for value in record[key]))
        _need(isinstance(record['counters'], dict))
        _need(all(_string(key) and type(value) is int and value >= 0
                  for key, value in record['counters'].items()))


def reduce_paragraph_closure(candidates, historical, *, containment):
    """Join supplied fingerprints and preserve history; incomplete coverage stays unknown.

    Inputs must already be authenticated by the caller. Normalized hashes must
    use casefold_collapsed_whitespace_v1. No files or external services are read.
    """
    _need(all(isinstance(value, list) for value in (candidates, historical, containment)))
    records = candidates + historical
    for record in candidates:
        _validate(record, False)
    for record in historical:
        _validate(record, True)
    _need(len({row['id'] for row in records}) == len(records))
    parents = list(range(len(records)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(left, right):
        left, right = find(left), find(right)
        if left != right:
            parents[max(left, right)] = min(left, right)

    raw_owners, normalized_owners, alias_owners, group_owners = {}, {}, {}, {}

    def bind(owners, key, index):
        join(owners.setdefault(key, index), index)

    normalization_missing = False
    for index, record in enumerate(records):
        for field in record['fields'].values():
            bind(raw_owners, field['sha256'], index)
            normalized = field['normalized_sha256']
            if normalized is None:
                normalization_missing = True
            else:
                bind(normalized_owners, normalized, index)
        for alias in record['aliases']:
            bind(alias_owners, (alias['source'], alias['source_id']), index)
        if index >= len(candidates):
            bind(group_owners, record['group_id'], index)

    relations = {}
    for comparison in containment:
        _need(isinstance(comparison, dict) and set(comparison) == {'left_sha256', 'right_sha256', 'relation'})
        left, right, relation = (comparison[key] for key in ('left_sha256', 'right_sha256', 'relation'))
        _need(_hash(left) and _hash(right) and left in raw_owners and right in raw_owners)
        _need(relation in ('disjoint', 'overlap'))
        _need(left != right or relation == 'overlap')
        pair = tuple(sorted((left, right)))
        _need(relations.setdefault(pair, relation) == relation)
        if relation == 'overlap':
            join(raw_owners[left], raw_owners[right])

    grouped = {}
    for index, record in enumerate(records):
        grouped.setdefault(find(index), []).append(record)
    hash_groups = {digest: find(index) for digest, index in raw_owners.items()}
    component_hashes = {root: set() for root in grouped}
    for digest, root in hash_groups.items():
        component_hashes[root].add(digest)

    # Count supplied disjoint neighbours outside each final component. Since a
    # raw hash has exactly one owner component, these counts establish complete
    # cross-component coverage without constructing the Cartesian pair universe.
    outside_disjoint = dict.fromkeys(raw_owners, 0)
    for (left, right), relation in relations.items():
        if relation == 'disjoint' and hash_groups[left] != hash_groups[right]:
            outside_disjoint[left] += 1
            outside_disjoint[right] += 1
    containment_missing = {
        root: any(outside_disjoint[digest] != len(raw_owners)-len(hashes) for digest in hashes)
        for root, hashes in component_hashes.items()
    }

    candidate_ids = {record['id'] for record in candidates}
    components, outcomes = [], []
    for root, members in grouped.items():
        old = sorted((row for row in members if row['id'] not in candidate_ids), key=lambda row: row['id'])
        for key in ('group_id', 'split', 'original_split', 'purpose'):
            _need(len({row[key] for row in old}) <= 1)
        component_id = min(row['id'] for row in members)
        member_candidates = sorted(row['id'] for row in members if row['id'] in candidate_ids)
        aliases = sorted({(alias['source'], alias['source_id'])
                          for row in members for alias in row['aliases']})
        components.append(dict(component_id=component_id, candidate_ids=member_candidates,
                               source_document_sha256s=sorted({row['fields']['source_document']['sha256']
                                   for row in members if 'source_document' in row['fields']}),
                               aliases=[dict(source=source, source_id=identity) for source, identity in aliases],
                               historical_records=copy.deepcopy(old)))
        exclusions, unresolved = [], []
        if any(row['rejections'] for row in old):
            exclusions.append('historical_rejection')
        if any((row['split'], row['original_split'], row['purpose']) !=
               ('train', 'train', 'train_candidates_not_admitted') for row in old):
            exclusions.append('nontraining_history')
        if any(row['counters'].get('construction_attempts', 0) > 0 for row in old):
            exclusions.append('prior_construction_attempt')
        if containment_missing[root]:
            unresolved.append('containment_coverage_missing')
        if normalization_missing:
            unresolved.append('normalization_coverage_missing')
        status = ('excluded' if exclusions else 'unresolved' if unresolved
                  else 'source_preparation_comparisons_complete')
        for identifier in member_candidates:
            outcomes.append(dict(candidate_id=identifier, component_id=component_id,
                                 group_kind='known_prior_group' if old else 'new_provisional_group',
                                 historical_group_id=old[0]['group_id'] if old else None,
                                 split=old[0]['split'] if old else None,
                                 purpose=old[0]['purpose'] if old else None,
                                 status=status, exclusions=list(exclusions), unresolved=list(unresolved),
                                 historical_record_ids=[row['id'] for row in old]))
    return dict(scope='supplied_metadata_only_no_admission_authority',
                components=sorted(components, key=lambda row: row['component_id']),
                candidates=sorted(outcomes, key=lambda row: row['candidate_id']))
