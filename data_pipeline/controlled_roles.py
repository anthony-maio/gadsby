"""Pure projection of recorded reservations from caller-authenticated metadata.

This module performs no reads and grants no provenance or execution authority.
Every observation is retained in input order, including alternate pair hashes.
"""
from collections import Counter
import hashlib
import json
import math
import re


_FIELDS = {'id', 'group_id', 'source_sha256', 'candidate_sha256', 'role'}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _object(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def _constant(value):
    raise ValueError('nonfinite JSON number')


def _float(value):
    number = float(value)
    _need(math.isfinite(number), 'nonfinite JSON number')
    return number


def _parse(raw):
    _need(type(raw) is bytes, 'raw input must be bytes')
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=_object,
                          parse_constant=_constant, parse_float=_float)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError('invalid JSON encoding or nesting') from exc


def _canonical(value, *, ascii=True):
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=ascii, allow_nan=False).encode('utf-8')
    except (UnicodeError, RecursionError) as exc:
        raise ValueError('invalid canonical JSON') from exc


def _string(value):
    _need(type(value) is str and bool(value.strip()) and value == value.strip()
          and not any(ord(char) < 32 or ord(char) == 127 for char in value),
          'invalid identity or purpose')
    try:
        value.encode('utf-8')
    except UnicodeError as exc:
        raise ValueError('invalid string encoding') from exc
    return value


def _hash(value):
    _need(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None,
          'invalid canonical SHA256')
    return value


def _mapping(value):
    _need(type(value) is dict, 'expected JSON object')
    return value


def _list(value):
    _need(type(value) is list, 'expected JSON array')
    return value


def _pair(row, role):
    _mapping(row)
    return dict(id=_string(row.get('id')), group_id=_string(row.get('group_id')),
                source_sha256=_hash(row.get('source_sha256')),
                candidate_sha256=_hash(row.get('candidate_sha256')), role=_string(role))


def project_existing_roles(manifest_raw, roles_raw, controlled_raw, captured_raw, *,
                           expected_counts=(59991, 22690, 300, 460)):
    """Validate complete metadata joins and return ordered five-field role rows.

    The caller authenticates file bytes, paths, provenance and access scope.
    Counts are (manifest rows, components/roles, controlled rows, captured rows).
    This projection never reassigns purposes or removes repeated observations.
    """
    _need(type(expected_counts) is tuple and len(expected_counts) == 4 and
          all(type(value) is int and value >= 0 for value in expected_counts),
          'invalid expected counts')
    manifest = _mapping(_parse(manifest_raw))
    controlled = _list(_parse(controlled_raw))
    captured = _mapping(_parse(captured_raw))
    _need(type(roles_raw) is bytes, 'role input must be bytes')
    roles = [_mapping(_parse(line)) for line in roles_raw.splitlines() if line.strip()]
    content = dict(manifest)
    embedded = _hash(content.pop('manifest_sha256', None))
    _need(hashlib.sha256(_canonical(content, ascii=False)).hexdigest() == embedded,
          'manifest canonical hash mismatch')
    rows = _list(manifest.get('rows'))
    components = _list(manifest.get('components'))
    _need(len(rows) == expected_counts[0] and
          len(components) == len(roles) == expected_counts[1], 'original count mismatch')
    groups, role_groups, sources, aliases = {}, {}, {}, {}
    for role in roles:
        group = _string(role.get('group_id'))
        _need(group not in role_groups, 'duplicate role group')
        _string(role.get('purpose'))
        role_groups[group] = role
    for component in components:
        _mapping(component)
        group = _string(component.get('group_id'))
        _need(group not in groups and group in role_groups, 'component group mismatch')
        role = role_groups[group]
        _need(all(key in role and role[key] == value for key, value in component.items()),
              'role/component mismatch')
        _string(component.get('split'))
        component_sources = _list(component.get('source_sha256s'))
        component_aliases = _list(component.get('aliases'))
        _need(bool(component_sources) and bool(component_aliases), 'empty component coverage')
        canonical_source = _hash(component.get('canonical_source_sha256'))
        _need(canonical_source in component_sources, 'canonical source absent')
        for source in component_sources:
            _hash(source)
            _need(source not in sources, 'duplicate source ownership')
            sources[source] = group
        for alias in component_aliases:
            _mapping(alias)
            key = (_string(alias.get('source')), _string(alias.get('source_id')))
            _need(key not in aliases, 'duplicate alias ownership')
            aliases[key] = group
        groups[group] = component
    _need(set(groups) == set(role_groups), 'role group coverage mismatch')
    projected, seen_ids, seen_sources, seen_aliases = [], set(), set(), set()
    for row in rows:
        _mapping(row)
        identifier = _string(row.get('text_id'))
        group = _string(row.get('group_id'))
        source = _hash(row.get('source_sha256'))
        candidate = _hash(row.get('text_sha256'))
        alias = (_string(row.get('source')), _string(row.get('upstream_source_id')))
        _need(identifier not in seen_ids and group in groups, 'row identity/group mismatch')
        _need(_string(row.get('split')) == groups[group]['split'] and
              sources.get(source) == group and aliases.get(alias) == group,
              'row source/alias/split mismatch')
        seen_ids.add(identifier)
        seen_sources.add(source)
        seen_aliases.add(alias)
        projected.append(dict(id='editlens-' + identifier, group_id=group,
                              source_sha256=source, candidate_sha256=candidate,
                              role=role_groups[group]['purpose']))
    _need(seen_sources == set(sources) and seen_aliases == set(aliases),
          'incomplete source/alias coverage')
    controlled_count = 0
    for inventory in controlled:
        _mapping(inventory)
        _string(inventory.get('inventory'))
        _string(inventory.get('path'))
        _hash(inventory.get('sha256'))
        _need(inventory.get('attempt_status_verified_here') is False,
              'unexpected controlled verification state')
        purpose = _string(inventory.get('status'))
        inventory_rows = _list(inventory.get('rows'))
        pair_count = inventory.get('pair_count')
        _need(type(pair_count) is int and pair_count == len(inventory_rows),
              'controlled pair count mismatch')
        inventory_groups, splits = set(), Counter()
        for row in inventory_rows:
            projected.append(_pair(row, purpose))
            inventory_groups.add(row['group_id'])
            splits[_string(row.get('split'))] += 1
        declared_groups = _list(inventory.get('groups'))
        for group in declared_groups:
            _string(group)
        _need(len(declared_groups) == len(inventory_groups) and
              set(declared_groups) == inventory_groups, 'controlled group coverage mismatch')
        declared_splits = _mapping(inventory.get('split_counts'))
        _need(all(type(count) is int and count >= 0 for count in declared_splits.values())
              and declared_splits == dict(splits), 'controlled split coverage mismatch')
        controlled_count += len(inventory_rows)
    _need(controlled_count == expected_counts[2], 'controlled count mismatch')
    _need(captured.get('kind') == 'current_reservation_subjects_v1' and
          captured.get('state') == 'unreviewed_subjects_only', 'captured schema mismatch')
    captured_rows = _list(captured.get('aggregate_rows'))
    _need(len(captured_rows) == expected_counts[3], 'captured count mismatch')
    captured_hash = _hash(captured.get('aggregate_rows_sha256'))
    _need(hashlib.sha256(_canonical(captured_rows)).hexdigest() == captured_hash,
          'captured aggregate hash mismatch')
    for row in captured_rows:
        _mapping(row)
        _need(set(row) == _FIELDS, 'captured row fields mismatch')
        projected.append(_pair(row, row.get('role')))
    return projected
