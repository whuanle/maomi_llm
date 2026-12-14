"""Pinned CPU Transformers oracle; never imports a Maomi tokenizer, runtime or exporter."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
PINS = ROOT / 'tools/model-export/jevembed_source.json'
AUDIT = ROOT / 'artifacts/embedding-family-split/jevembed-tokenizer-audit-goldens.json'
AUDIT_SHA = '4d0c8b50a727c7ab2866e7ac704e6a5ecb32003233a6eca2de7d800af72d7cbd'
GATES = {'exact_token_ids': True, 'exact_truncation': True, 'vector_max_abs': 1e-4,
         'vector_min_cosine': .99999, 'final_hidden_max_abs': .001,
         'unit_norm_abs': 1e-5, 'all_finite': True}
CASES = [
    ('empty', ''), ('hello', 'hello world'),
    ('multilingual', 'The small cat waits beside the window. 今天天气很好，我们一起学习。'),
    ('decomposed_nfc', '  Cafe\u0301 naïve résumé; café  '),
    ('astral', '\U00010400ABC \U0001d7d8\U0001d7d9\U0001d7da １２３ 😀'),
    ('literal_eos', 'a<|endoftext|>b'),
    ('extra_markers', '<think>first</think><tool_call>{"name":"search"}</tool_call>'),
    ('query', 'Instruct: Given a question, retrieve relevant documents that answer the question\nQuery: What is photosynthesis?'),
    ('python_strip', '\u001c\u001d\u001e\u001f  hello\u0085'),
    ('positions32', ' '.join('word' for _ in range(31))),
    ('positions64', ' '.join('word' for _ in range(63))),
    ('whitespace', "   x\r\n  y\t 'S 'ſ can't\u200b\ufeff"),
]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def require(value, reason):
    if not value: raise ValueError(reason)


def enforce_secondary_gates(comparisons):
    """Reject failed agreement after diagnostic evidence has been saved."""
    failed = []
    for row in comparisons:
        metrics = [row['vector_max_abs'], row['vector_cosine'], row['final_hidden_max_abs']]
        passed = (all(math.isfinite(x) for x in metrics)
                  and 0 <= row['vector_max_abs'] <= GATES['vector_max_abs']
                  and row['vector_cosine'] >= GATES['vector_min_cosine']
                  and 0 <= row['final_hidden_max_abs'] <= GATES['final_hidden_max_abs'])
        if not passed: failed.append(row['name'])
    require(not failed, 'Official SDPA comparison failed frozen gates: ' + ', '.join(failed))


def persist(path, payload):
    """Atomic create, or prove an existing asset is identical. Never replace a different golden."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == payload, 'Refuse different existing oracle: ' + str(path))
        return
    fd, temp = tempfile.mkstemp(prefix='.reference-', dir=path.parent)
    temporary = Path(temp)
    try:
        with os.fdopen(fd, 'wb') as f: f.write(payload); f.flush(); os.fsync(f.fileno())
        os.link(temporary, path)
    finally: temporary.unlink(missing_ok=True)


def save_json(path, value):
    persist(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf8'))


def verify_sources(model_dir, spec):
    for name, pin in spec['files'].items():
        path = model_dir / name
        require(path.stat().st_size == pin['bytes'] and sha256(path) == pin['sha256'], 'Source integrity: ' + name)
    import transformers
    for name, expected in spec['implementation_files'].items():
        require(sha256(Path(transformers.__file__).parent / name) == expected, 'Implementation integrity: ' + name)
    for name, expected in spec['versions'].items():
        require(importlib.metadata.version(name) == expected, 'Version mismatch: ' + name)
    require(sha256(AUDIT) == AUDIT_SHA, 'Independent tokenizer-audit pin')


def unicode_ranges():
    """Ask the pinned tokenizers Oniguruma engine directly, including unassigned scalars."""
    from tokenizers import Regex
    from tokenizers.pre_tokenizers import Split
    result = {'engine': 'tokenizers 0.21.4 Regex/Oniguruma, Split behavior=removed',
              'probe': 'A category match removes the entire single Unicode scalar; lone surrogates excluded.',
              'scalar_count': 0x110000 - 0x800, 'ranges': {}}
    for label in ['L', 'N']:
        operation = Split(Regex('\\p{' + label + '}'), behavior='removed')
        ranges = []; first = last = None
        for code in range(0x110000):
            if 0xd800 <= code <= 0xdfff: continue
            included = operation.pre_tokenize_str(chr(code)) == []
            if included:
                if first is None: first = code
                last = code
            elif first is not None:
                ranges.append([first, last]); first = last = None
        if first is not None: ranges.append([first, last])
        result['ranges'][label] = ranges
    return result


def tokenizer_goldens(tokenizer, model_id):
    audit = json.loads(AUDIT.read_text(encoding='utf8'))['profiles'][model_id]
    checked = 0
    for case in audit['cases']:
        if 'st_ids' not in case: continue
        result = tokenizer(case['text'].strip(), add_special_tokens=True, truncation=True, max_length=1024)
        require(result['input_ids'] == case['st_ids'], 'Audit token mismatch: ' + case['name'])
        require(result['attention_mask'] == case['st_attention_mask'], 'Audit mask mismatch: ' + case['name'])
        checked += 1
    return checked


def raw_array(directory, relative, value):
    import torch
    require(bool(torch.isfinite(value).all()), 'Nonfinite oracle: ' + relative)
    array = value.detach().cpu().contiguous().numpy().astype('<f4', copy=False)
    payload = array.tobytes(); persist(directory / relative, payload)
    return {'path': relative, 'dtype': 'float32-le', 'shape': list(array.shape),
            'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}


def pooled(hidden, pooling):
    import torch
    import torch.nn.functional as F
    # Single unpadded sentence: all active positions, including postprocessor EOS.
    vector = hidden.mean(dim=1) if pooling == 'mean' else hidden[:, -1, :]
    vector = F.normalize(vector, p=2, dim=1, eps=1e-12)
    vector = F.normalize(vector, p=2, dim=1, eps=1e-12)
    require(bool(torch.isfinite(hidden).all()) and bool(torch.isfinite(vector).all()), 'Nonfinite reference hidden/vector')
    require(bool(((torch.linalg.vector_norm(vector, dim=1)-1).abs() <= GATES['unit_norm_abs']).all()),
            'Reference vector is not unit norm')
    return vector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id', choices=['jevembed-kalm-mini', 'jevembed-qwen3-0.6b'], required=True)
    p.add_argument('--root', type=Path, default=Path('G:/models/maomi-bench'))
    p.add_argument('--threads', type=int, choices=[2, 4], default=2)
    p.add_argument('--long-forward', action='store_true', help='Optional 1024-token forward in separate reference-long folder')
    a = p.parse_args(); model_dir = a.root / a.model_id
    spec = json.loads(PINS.read_text(encoding='utf8'))['models'][a.model_id]
    verify_sources(model_dir, spec)
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest'); torch.manual_seed(0)
    output = model_dir / 'maomi' / ('reference-long' if a.long_forward else 'reference')
    # Freeze gates before producing or observing any model output.
    save_json(output / 'contract.json', {'schema_version': 1, 'profile': spec['profile'], 'gates': GATES,
              'preprocess': 'Python str.strip; no named prompt; total max1024 includes appended EOS151643',
              'pooling': spec['pooling'], 'normalize': 'F.normalize p2 eps1e-12 twice',
              'primary_attention': 'eager', 'official_yaml_secondary_attention': 'sdpa',
              'trace_tuple': '0=raw embedding; 1..L-1=post residual layers0..L-2; L=final norm. Last raw layer absent.'})
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    audit_count = tokenizer_goldens(tokenizer, a.model_id)
    save_json(output / 'unicode-categories.json', unicode_ranges())
    boundaries = []
    for count in [1023, 1024]:
        text = ' '.join('a' for _ in range(count))
        raw = tokenizer(text, truncation=False, add_special_tokens=True)['input_ids']
        capped = tokenizer(text, truncation=True, max_length=1024, add_special_tokens=True)['input_ids']
        require(len(raw) == count+1 and len(capped) == 1024 and capped[-1] == 151643, 'Boundary fixture')
        boundaries.append(dict(content_tokens=count, text=text, original_total_tokens=len(raw),
                               truncated=len(raw)>1024, ids=capped, attention_mask=[1]*len(capped)))
    save_json(output / 'tokenizer-boundaries.json', boundaries)
    print(json.dumps({'phase': 'model_load', 'model': a.model_id, 'audit_cases': audit_count}), flush=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True,
                                     torch_dtype=torch.float32, attn_implementation='eager').eval()
    require(all(p.dtype == torch.float32 and p.device.type == 'cpu' for p in model.parameters()), 'CPU F32 model')
    corpus = [('boundary1024', boundaries[0]['text'])] if a.long_forward else CASES
    results = []
    for name, text in corpus:
        prepared = text.strip()
        raw_ids = tokenizer(prepared, add_special_tokens=True, truncation=False)['input_ids']
        tokens = tokenizer(prepared, add_special_tokens=True, truncation=True, max_length=1024, return_tensors='pt')
        with torch.inference_mode():
            result = model(**tokens, use_cache=False, output_hidden_states=True, return_dict=True)
            vector = pooled(result.last_hidden_state, spec['pooling'])
        row = {'name': name, 'text': text, 'prepared': prepared,
               'ids': tokens['input_ids'][0].tolist(), 'attention_mask': tokens['attention_mask'][0].tolist(),
               'original_total_tokens': len(raw_ids), 'truncated': len(raw_ids)>1024,
               'vector': vector[0].tolist(), 'vector_f32': raw_array(output, name+'/vector.f32', vector),
               'final_hidden': raw_array(output, name+'/final-hidden.f32', result.last_hidden_state)}
        if name in ['hello', 'multilingual']:
            require(len(result.hidden_states) == json.loads((model_dir/'config.json').read_bytes())['num_hidden_layers']+1,
                    'Hidden trace tuple length')
            row['layer_trace'] = [raw_array(output, name+f'/hidden-{i:02}.f32', hidden)
                                  for i, hidden in enumerate(result.hidden_states)]
        results.append(row)
        print(json.dumps({'phase': 'primary_complete', 'case': name, 'tokens': len(row['ids'])}), flush=True)
    # Reload the same checkpoint with the actual official YAML backend; don't derive SDPA by editing config only.
    del model, result
    import gc
    gc.collect()
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True,
                                     torch_dtype=torch.float32, attn_implementation='sdpa').eval()
    comparisons = []
    for row in results:
        tokens = tokenizer(row['prepared'], add_special_tokens=True, truncation=True, max_length=1024, return_tensors='pt')
        with torch.inference_mode():
            hidden = model(**tokens, use_cache=False, return_dict=True).last_hidden_state
            vector = pooled(hidden, spec['pooling'])
        eager = torch.tensor(row['vector'], dtype=torch.float32).reshape(1, -1)
        row['official_sdpa_hidden'] = raw_array(output, row['name']+'/official-sdpa-hidden.f32', hidden)
        row['official_sdpa_vector'] = vector[0].tolist()
        row['official_sdpa_vector_f32'] = raw_array(output, row['name']+'/official-sdpa-vector.f32', vector)
        import numpy as np
        eager_hidden = torch.from_numpy(np.fromfile(output/row['final_hidden']['path'], dtype='<f4').copy()).reshape(hidden.shape)
        comparison = {'name': row['name'], 'vector_max_abs': float((vector-eager).abs().max()),
                      'vector_cosine': float(torch.nn.functional.cosine_similarity(vector, eager)[0]),
                      'final_hidden_max_abs': float((hidden-eager_hidden).abs().max())}
        require(all(math.isfinite(comparison[k]) for k in ['vector_max_abs', 'vector_cosine', 'final_hidden_max_abs']),
                'Nonfinite eager/SDPA comparison')
        comparison['within_frozen_gates'] = (comparison['vector_max_abs'] <= GATES['vector_max_abs']
                                            and comparison['vector_cosine'] >= GATES['vector_min_cosine']
                                            and comparison['final_hidden_max_abs'] <= GATES['final_hidden_max_abs'])
        comparisons.append(comparison)
        print(json.dumps({'phase': 'secondary_complete', **comparison}), flush=True)
    # Elapsed measurements are operational observations only, never inference throughput claims.
    record = {'schema_version': 1, 'profile': spec['profile'], 'source': spec,
              'versions': {n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'tokenizers', 'safetensors', 'sentence-transformers']},
              'environment': {'platform': platform.platform(), 'processor': platform.processor(),
                              'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
                              'torch_cpu_capability': torch.backends.cpu.get_cpu_capability(),
                              'arithmetic': 'CPU float32, eager primary; official SDPA secondary; highest matmul precision',
                              'timing': 'No performance result; concurrent compilation/inference may be active.'},
              'tokenizer_audit_sha256': AUDIT_SHA, 'tokenizer_audit_cases_passed': audit_count,
              'gates': GATES, 'cases': results, 'eager_vs_official_sdpa': comparisons,
              'maomi_comparison': 'NOT RUN; no C# support or quality claim follows from reference generation'}
    save_json(output / 'references.json', record)
    enforce_secondary_gates(comparisons)
    print(json.dumps({'phase': 'complete', 'model': a.model_id, 'cases': len(results),
                      'reference': str(output/'references.json'), 'sha256': sha256(output/'references.json')}), flush=True)


if __name__ == '__main__': main()
