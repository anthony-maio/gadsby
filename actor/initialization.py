"""Local artifact and supplied native base-state integrity, before adapters."""

import hashlib
import json
import math
import re
import stat
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizerFast


_GIB = 1024 ** 3
_MIB = 1024 ** 2
_REMOVED = {'_name_or_path', '_commit_hash', 'transformers_version', 'dtype',
            'torch_dtype', '_attn_implementation_internal', '_attn_implementation_autoset'}
_DTYPES = {'float32': torch.float32, 'bfloat16': torch.bfloat16,
           'int64': torch.int64, 'bool': torch.bool}
_CONVERSIONS = {'none', 'bfloat16_to_float32', 'float32_to_bfloat16_exact'}
_TOKEN_FILES = {'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                'added_tokens.json', 'vocab.json', 'merges.txt', 'chat_template.jinja'}


def _require(condition):
    if not condition:
        raise ValueError('Initialization integrity mismatch')


def _keys(obj, keys):
    _require(type(obj) is dict and set(obj) == set(keys.split()))


def _text(value):
    _require(type(value) is str and bool(value))


def _integer(value, minimum=0):
    _require(type(value) is int and value >= minimum)


def _hash(value):
    _require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('utf-8')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result)
        result[key] = value
    return result


def _json(data):
    def invalid(_):
        raise ValueError('Nonfinite JSON number')
    result = json.loads(data, object_pairs_hook=_pairs, parse_constant=invalid)
    # Reject overflowing finite JSON literals too.
    _canonical(result)
    _require(type(result) is dict)
    return result


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _regular(path):
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode))
    return _identity(info)


def _read(path, limit, collect=True):
    before = _regular(path)
    _require(0 < before[2] <= limit)
    digest = hashlib.sha256()
    chunks = []
    count = 0
    with path.open('rb') as stream:
        import os
        _require(_identity(os.fstat(stream.fileno())) == before)
        while chunk := stream.read(1024 * 1024):
            count += len(chunk)
            _require(count <= limit)
            digest.update(chunk)
            if collect:
                chunks.append(chunk)
        _require(_identity(os.fstat(stream.fileno())) == before)
    _require(_regular(path) == before and count == before[2])
    return digest.hexdigest(), count, b''.join(chunks), before


def _tensor_digest(tensor):
    _require(sys.byteorder == 'little' and tensor.layout == torch.strided
             and tensor.device.type != 'meta' and not tensor.is_quantized)
    dtype = str(tensor.dtype).removeprefix('torch.')
    _require(dtype in _DTYPES)
    value = tensor.detach().cpu().contiguous()
    if value.is_floating_point():
        _require(bool(torch.isfinite(value).all()))
    raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
    return _sha(_canonical({'dtype': dtype, 'shape': list(value.shape)}) + bytes([0]) + raw)


def _manifest_schema(m):
    _keys(m, 'kind schema_version purpose base tokenizer load_policy files tensors aliases')
    _require(m['kind'] == 'sft_base_initialization_manifest_v1')
    _integer(m['schema_version'], 1)
    _require(m['schema_version'] == 1 and m['purpose'] in
             {'invented_cpu_fixture', 'externally_reviewed_base'})
    b, t, p = m['base'], m['tokenizer'], m['load_policy']
    _keys(b, 'model_id revision model_class config_class config_semantics_sha256')
    _keys(t, 'model_id revision tokenizer_class semantics_sha256')
    for obj in (b, t):
        for value in obj.values():
            _text(value)
        _require(re.fullmatch('[0-9a-f]{40}', obj['revision']) is not None)
    _hash(b['config_semantics_sha256'])
    _hash(t['semantics_sha256'])
    _require(t['model_id'] == b['model_id'] and t['revision'] == b['revision'])
    if m['purpose'] == 'externally_reviewed_base':
        _require((b['model_id'], b['revision']) ==
                 ('Qwen/Qwen3-1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'))
    _keys(p, 'floating_dtype_conversion attention')
    _require(p['floating_dtype_conversion'] in _CONVERSIONS and p['attention'] in {'eager', 'sdpa'})
    _require(type(m['files']) is list and 1 <= len(m['files']) <= 64)
    names = []
    total = nonweight = 0
    roles = {}
    for f in m['files']:
        _keys(f, 'path role bytes sha256')
        name = f['path']
        _text(name)
        _require('/' not in name and '\\' not in name and ':' not in name and name not in {'.', '..'})
        _integer(f['bytes'], 1)
        _hash(f['sha256'])
        role = ('model_config' if name == 'config.json' else 'generation_config'
                if name == 'generation_config.json' else 'weight_index'
                if name == 'model.safetensors.index.json' else 'weights'
                if name == 'model.safetensors' or re.fullmatch(r'model-\d{5}-of-\d{5}\.safetensors', name)
                else 'tokenizer' if name in _TOKEN_FILES else None)
        _require(role is not None and f['role'] == role)
        _require(f['bytes'] <= (8 * _GIB if role == 'weights' else 32 * _MIB))
        total += f['bytes']
        if role != 'weights':
            nonweight += f['bytes']
        roles[name] = role
        names.append(name)
    _require(names == sorted(set(names)) and total <= 16 * _GIB and nonweight <= 64 * _MIB)
    _require({'config.json', 'tokenizer.json', 'tokenizer_config.json'} <= set(names))
    weights = sorted(name for name in names if roles[name] == 'weights')
    if weights == ['model.safetensors']:
        _require('model.safetensors.index.json' not in names)
    else:
        _require(1 <= len(weights) <= 16 and 'model.safetensors.index.json' in names)
        _require(weights == [f'model-{i:05d}-of-{len(weights):05d}.safetensors'
                             for i in range(1, len(weights) + 1)])
    _require(type(m['tensors']) is dict and 1 <= len(m['tensors']) <= 16384)
    for name, entry in m['tensors'].items():
        _text(name)
        _keys(entry, 'file shape dtype sha256')
        _require(entry['file'] in weights and entry['dtype'] in _DTYPES)
        _hash(entry['sha256'])
        _require(type(entry['shape']) is list and len(entry['shape']) <= 8)
        for dim in entry['shape']:
            _integer(dim)
        _require(math.prod(entry['shape']) * torch.empty((), dtype=_DTYPES[entry['dtype']]).element_size() <= 8 * _GIB)
    _require(type(m['aliases']) is dict)
    for alias, target in m['aliases'].items():
        _text(alias)
        _text(target)
        _require(alias != target and target in m['tensors'] and target not in m['aliases'])
    return weights


def _source(root, entry, name):
    with safe_open(root / entry['file'], framework='pt', device='cpu') as stream:
        return stream.get_tensor(name)


def authenticate_base_artifacts(manifest_path, *, expected_sha256):
    """Authenticate a bounded externally pinned local bundle, without loading a model."""
    _hash(expected_sha256)
    path = Path(manifest_path).absolute()
    _require(not path.is_symlink())
    digest, _, raw, _ = _read(path, _MIB)
    _require(digest == expected_sha256)
    path = path.resolve(strict=True)
    m = _json(raw)
    weights = _manifest_schema(m)
    root = path.parent / 'base'
    _require(not root.is_symlink() and root.is_dir())
    _require(all(not parent.is_symlink() for parent in root.parents))
    root = root.resolve(strict=True)
    _require(set(p.name for p in root.iterdir()) == {f['path'] for f in m['files']})
    stamps, parsed = {}, {}
    for f in m['files']:
        asset = root / f['path']
        digest, length, data, stamp = _read(asset, f['bytes'], f['role'] != 'weights')
        _require(digest == f['sha256'] and length == f['bytes'])
        stamps[f['path']] = stamp
        if f['path'].endswith('.json'):
            parsed[f['path']] = _json(data)
    actual = {}
    total_bytes = 0
    floating = False
    for name in weights:
        with safe_open(root / name, framework='pt', device='cpu') as stream:
            _require(stream.metadata() in (None, {'format': 'pt'}))
            _require(bool(list(stream.keys())))
            for key in stream.keys():
                _require(key not in actual and key in m['tensors'])
                entry = m['tensors'][key]
                tensor = stream.get_tensor(key)
                _require(entry['file'] == name and list(tensor.shape) == entry['shape']
                         and str(tensor.dtype).removeprefix('torch.') == entry['dtype'])
                _require(_tensor_digest(tensor) == entry['sha256'])
                total_bytes += tensor.numel() * tensor.element_size()
                floating |= tensor.is_floating_point() and tensor.numel() > 0
                actual[key] = name
    _require(set(actual) == set(m['tensors']) and floating)
    if 'model.safetensors.index.json' in parsed:
        index = parsed['model.safetensors.index.json']
        _keys(index, 'metadata weight_map')
        _keys(index['metadata'], 'total_size')
        _integer(index['metadata']['total_size'])
        _require(index['metadata']['total_size'] == total_bytes and index['weight_map'] == actual)
    for alias, target in m['aliases'].items():
        if alias in m['tensors']:
            _require(_tensor_digest(_source(root, m['tensors'][alias], alias)) ==
                     _tensor_digest(_source(root, m['tensors'][target], target)))
    _require(all(_regular(root / name) == stamp for name, stamp in stamps.items()))
    _require(_read(path, _MIB)[0] == expected_sha256)
    return {'kind': 'sft_base_artifact_context_v1', 'schema_version': 1,
            'manifest_path': str(path), 'manifest_sha256': expected_sha256,
            'artifact_root': str(root), 'manifest': m}


def _qualified(obj):
    return type(obj).__module__ + '.' + type(obj).__name__


def _native(obj, parent, declared):
    _require(isinstance(obj, parent) and type(obj).__module__.startswith('transformers.')
             and _qualified(obj) == declared)
    owner = sys.modules.get(type(obj).__module__)
    _require(owner is not None and vars(owner).get(type(obj).__name__) is type(obj))


def _config(config, m):
    required = {'mode', 'lane', 'device', 'seed', 'model', 'initialization', 'bf16', 'peft'}
    optional = {'fp16', 'attn_implementation', 'max_steps', 'learning_rate', 'max_length',
                'per_device_train_batch_size', 'gradient_accumulation_steps', 'gradient_checkpointing',
                'local_files_only', 'training_limits', 'model_origin', 'editor_protocol', 'inverse_admission'}
    _require(type(config) is dict and required <= set(config) <= required | optional)
    _require(config['mode'] in {'train', 'smoke'} and config['lane'] in {'baseline', 'research'}
             and config['device'] in {'cpu', 'cuda'})
    _integer(config['seed'])
    _require(type(config['bf16']) is bool and config.get('fp16', False) is False)
    _keys(config['model'], 'id revision')
    _require(config['model'] == {'id': m['base']['model_id'], 'revision': m['base']['revision']})
    if m['purpose'] == 'invented_cpu_fixture':
        _require(config['mode'] == 'smoke' and config['device'] == 'cpu')
    _require(config.get('attn_implementation', 'sdpa') == m['load_policy']['attention'])
    peft = config['peft']
    _require(type(peft) is dict and set(peft) in
             ({'r', 'lora_alpha', 'lora_dropout', 'target_modules'},
              {'r', 'lora_alpha', 'lora_dropout', 'target_modules', 'task_type'}))
    _require(type(peft['r']) is int and peft['r'] == 32 and type(peft['lora_alpha']) is int
             and peft['lora_alpha'] == 64 and type(peft['lora_dropout']) in (int, float)
             and peft['lora_dropout'] == 0 and peft['target_modules'] == 'all-linear'
             and peft.get('task_type', 'CAUSAL_LM') == 'CAUSAL_LM')


def _config_digest(config):
    return _sha(_canonical({k: v for k, v in config.to_dict().items() if k not in _REMOVED}))


def _tokenizer_digest(t):
    extra = getattr(t, 'additional_special_tokens_ids', None)
    if extra is None:
        extra = getattr(t, 'extra_special_tokens_ids', [])
    _require(type(extra) is list and all(type(x) is int for x in extra))
    projection = {'class': _qualified(t), 'backend': _json(t.backend_tokenizer.to_str()),
                  'vocab': t.get_vocab(), 'added_vocab': t.get_added_vocab(),
                  'special_tokens_map': t.special_tokens_map,
                  'additional_special_tokens_ids': extra, 'model_max_length': t.model_max_length,
                  'padding_side': t.padding_side, 'truncation_side': t.truncation_side,
                  'chat_template': t.chat_template}
    for key in ('bos_token_id', 'eos_token_id', 'pad_token_id', 'unk_token_id'):
        value = getattr(t, key)
        _require(value is None or type(value) is int)
        projection[key] = value
    _integer(t.model_max_length, 1)
    _require(t.padding_side in {'left', 'right'} and t.truncation_side in {'left', 'right'})
    _require(t.chat_template is None or type(t.chat_template) is str or
             (type(t.chat_template) is dict and all(type(k) is str and type(v) is str
                                                   for k, v in t.chat_template.items())))
    return _sha(_canonical(projection))


def verify_fresh_base_model(model, tokenizer, *, base_context, config):
    """Compare supplied native objects to authenticated tensors, without creating state."""
    _keys(base_context, 'kind schema_version manifest_path manifest_sha256 artifact_root manifest')
    _integer(base_context['schema_version'], 1)
    _require(base_context['schema_version'] == 1)
    _require(type(config) is dict and 'initialization' in config)
    pin = config['initialization']
    _keys(pin, 'path sha256')
    context = authenticate_base_artifacts(pin['path'], expected_sha256=pin['sha256'])
    _require(_canonical(context) == _canonical(base_context))
    m = context['manifest']
    _config(config, m)
    _native(model, PreTrainedModel, m['base']['model_class'])
    _native(model.config, PretrainedConfig, m['base']['config_class'])
    _native(tokenizer, PreTrainedTokenizerFast, m['tokenizer']['tokenizer_class'])
    _require(not getattr(model, 'peft_config', None))
    for flag in ('_hf_peft_config_loaded', 'is_loaded_in_4bit', 'is_loaded_in_8bit'):
        _require(not getattr(model, flag, False))
    _require(getattr(model, 'hf_quantizer', None) is None
             and getattr(model.config, 'quantization_config', None) is None)
    root = Path(context['artifact_root'])
    expanded = type(model.config).from_dict(_json(_read(root / 'config.json', 32 * _MIB)[2]))
    _require(_config_digest(expanded) == _config_digest(model.config) == m['base']['config_semantics_sha256'])
    _require(model.config._attn_implementation == m['load_policy']['attention'])
    _require(_tokenizer_digest(tokenizer) == m['tokenizer']['semantics_sha256'])
    state = model.state_dict()
    _require(set(state) == set(m['tensors']) | set(m['aliases']))
    regions = {}
    conversion = m['load_policy']['floating_dtype_conversion']
    for name, loaded in state.items():
        canonical = m['aliases'].get(name, name)
        entry = m['tensors'][canonical]
        expected = _source(root, entry, canonical)
        if expected.is_floating_point():
            if conversion == 'bfloat16_to_float32':
                _require(expected.dtype == torch.bfloat16)
                expected = expected.to(torch.float32)
            elif conversion == 'float32_to_bfloat16_exact':
                _require(expected.dtype == torch.float32)
                converted = expected.to(torch.bfloat16)
                _require(_tensor_digest(converted.to(torch.float32)) == _tensor_digest(expected))
                expected = converted
            _require(loaded.dtype == (torch.bfloat16 if config['bf16'] else torch.float32))
        _require(_tensor_digest(loaded) == _tensor_digest(expected))
        _require(loaded.device.type == config['device'])
        region = (str(loaded.device), loaded.untyped_storage()._cdata, loaded.storage_offset(),
                  tuple(loaded.shape), tuple(loaded.stride()), loaded.dtype)
        if region in regions:
            _require(regions[region] == canonical)
        else:
            regions[region] = canonical
        if name in m['aliases']:
            target = state[canonical]
            _require(loaded.untyped_storage()._cdata == target.untyped_storage()._cdata
                     and loaded.device == target.device and loaded.storage_offset() == target.storage_offset()
                     and loaded.shape == target.shape and loaded.dtype == target.dtype
                     and loaded.stride() == target.stride())
    _require(authenticate_base_artifacts(pin['path'], expected_sha256=pin['sha256']) == context)
    return {'kind': 'sft_base_integrity_receipt_v1', 'schema_version': 1,
            'initialization_kind': 'base_verified_before_adapter', 'manifest_sha256': pin['sha256'],
            'purpose': m['purpose'], 'base_model_id': m['base']['model_id'],
            'base_revision': m['base']['revision'], 'model_class': _qualified(model),
            'tokenizer_class': _qualified(tokenizer),
            'config_semantics_sha256': m['base']['config_semantics_sha256'],
            'tokenizer_semantics_sha256': m['tokenizer']['semantics_sha256'],
            'file_count': len(m['files']), 'stored_tensor_count': len(m['tensors']),
            'loaded_tensor_count': len(state), 'alias_count': len(m['aliases']),
            'floating_dtype_conversion': conversion, 'artifact_bindings_verified': True,
            'loaded_tensor_identity_verified': True, 'preexisting_adapter_absent': True,
            'resume_inputs_absent': True, 'official_upstream_provenance_verified': False,
            'fresh_adapter_created': False, 'optimizer_created': False, 'scheduler_created': False,
            'data_admission_authorized': False, 'training_authorized': False}
