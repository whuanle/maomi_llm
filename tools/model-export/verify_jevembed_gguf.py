"""Independent bounded GGUF reader and source-byte verification; no exporter imports."""
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import math
from pathlib import Path
import struct


def digest(path, offset=0, length=None):
    h = hashlib.sha256()
    with path.open('rb') as f:
        f.seek(offset)
        left = path.stat().st_size - offset if length is None else length
        while left:
            block = f.read(min(left, 4 * 1024 * 1024))
            if not block: raise ValueError('Unexpected EOF')
            h.update(block); left -= len(block)
    return h.hexdigest()


def require(value, why):
    if not value: raise ValueError(why)


def read_gguf(path):
    """Parse public GGUF-v3 encoding independently; no writer layout imports."""
    size = path.stat().st_size
    with path.open('rb') as stream:
        def unpack(fmt):
            n = struct.calcsize(fmt); data = stream.read(n)
            require(len(data) == n, 'Truncated GGUF header')
            return struct.unpack(fmt, data)[0]
        def text():
            n = unpack('<Q'); require(n <= 1024 * 1024, 'Unbounded GGUF string')
            data = stream.read(n); require(len(data) == n, 'Truncated GGUF string')
            return data.decode('utf8', errors='strict')
        require(stream.read(4) == b'GGUF' and unpack('<I') == 3, 'GGUF v3 header')
        count = unpack('<Q'); fields = unpack('<Q')
        require(count < 10000 and fields < 1000, 'Unbounded GGUF table')
        metadata = {}
        for _ in range(fields):
            name = text(); require(name not in metadata, 'Duplicate metadata')
            kind = unpack('<I')
            if kind == 8: value = text()
            elif kind == 4: value = unpack('<I')
            elif kind == 7:
                value = unpack('<B'); require(value in [0, 1], 'Invalid bool'); value = bool(value)
            else: raise ValueError('Unexpected metadata type')
            metadata[name] = {'gguf_type': kind, 'value': value}
        tensors = {}
        for _ in range(count):
            name = text(); require(name not in tensors, 'Duplicate tensor')
            rank = unpack('<I'); require(0 < rank <= 4, 'Tensor rank')
            dims = [unpack('<Q') for _ in range(rank)]
            require(all(0 < n < 2**32 for n in dims), 'Tensor dimensions')
            kind = unpack('<I'); require(kind in [0, 24], 'Expected F32 or I8')
            offset = unpack('<Q'); length = math.prod(dims) * (4 if kind == 0 else 1)
            tensors[name] = dict(dimensions=dims, ggml_type=kind, offset=offset, bytes=length)
        alignment = metadata.get('general.alignment', {}).get('value', 32)
        require(alignment == 32, 'Expected GGUF alignment32')
        data_start = (stream.tell() + alignment - 1) // alignment * alignment
        end = 0
        for row in sorted(tensors.values(), key=lambda x: x['offset']):
            require(row['offset'] % alignment == 0 and row['offset'] >= end, 'Misalignment or tensor overlap')
            next_end = row['offset'] + row['bytes']
            require(data_start + next_end <= size, 'Tensor outside file')
            # This closed exporter uses the next aligned position, never sparse gaps.
            # Prove both file bounds and <=31 padding before seeking or reading.
            require(row['offset'] == (end + alignment - 1) // alignment * alignment,
                    'Noncanonical tensor padding')
            stream.seek(data_start + end)
            require(not any(stream.read(row['offset'] - end)), 'Nonzero GGUF padding')
            end = next_end
        require(data_start + end == size, 'GGUF trailing or missing data')
    return metadata, tensors, data_start


def independent_rope(model_dir, spec):
    import torch
    torch.set_num_threads(2)
    if spec['architecture'] == 'maomijevqwen2':
        source = importlib.util.spec_from_file_location('readback_reference_qwen2', model_dir / 'modeling.py')
        module = importlib.util.module_from_spec(source); source.loader.exec_module(module)
        operation = module.Qwen2RotaryEmbedding(64, max_position_embeddings=1024, base=1000000)
        values = operation(torch.empty(1, dtype=torch.float32), seq_len=1024)
    else:
        from transformers import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
        config = Qwen3Config.from_json_file(str(model_dir / 'config.json'))
        operation = Qwen3RotaryEmbedding(config)
        values = operation(torch.empty(1, dtype=torch.float32), torch.arange(1024).unsqueeze(0))
    return {name: tensor.detach().contiguous().numpy().astype('<f4', copy=False).tobytes()
            for name, tensor in zip(['rope.cos', 'rope.sin'], values)}


def verify(model_dir):
    pins = json.loads(Path(__file__).with_name('jevembed_source.json').read_text(encoding='utf8'))['models'][model_dir.name]
    for name, expected in pins['versions'].items():
        require(importlib.metadata.version(name) == expected, 'Version mismatch: ' + name)
    for name, pin in pins['files'].items():
        path = model_dir / name
        require(path.stat().st_size == pin['bytes'] and digest(path) == pin['sha256'], 'Source pin: ' + name)
    import transformers
    base = Path(transformers.__file__).parent
    for name, sha in pins['implementation_files'].items(): require(digest(base / name) == sha, 'Implementation pin: ' + name)
    folder = model_dir / 'maomi'; path = folder / 'jevembed-f32.gguf'
    manifest = json.loads((folder / 'jevembed-f32.manifest.json').read_text(encoding='utf8'))
    require(manifest['source'] == pins, 'Manifest source pins')
    require(path.stat().st_size == manifest['output']['bytes'] and digest(path) == manifest['output']['sha256'], 'Output SHA/length')
    metadata, tensors, data_start = read_gguf(path)
    require(metadata == manifest['metadata'], 'Metadata readback mismatch')
    require(data_start == manifest['gguf_data_start'], 'Data start readback mismatch')
    # Independently reconstruct required metadata, rather than trust the manifest.
    expected = {'general.architecture': (8, pins['architecture']), 'general.name': (8, pins['profile']),
                'general.license': (8, 'apache-2.0'), 'general.alignment': (4, 32),
                'maomi.schema_version': (4, 1), 'maomi.profile': (8, pins['profile']),
                'maomi.max_tokens': (4, 1024), 'maomi.causal': (7, pins['causal']),
                'maomi.pooling': (8, pins['pooling']),
                'maomi.config': (8, json.dumps(json.loads((model_dir / 'config.json').read_bytes()), separators=(',', ':')))}
    for key, filename in [('source', 'model.safetensors'), ('tokenizer', 'tokenizer.json'), ('config', 'config.json')]:
        expected['maomi.' + key + '_sha256'] = (8, pins['files'][filename]['sha256'])
    ropes = independent_rope(model_dir, pins)
    for key, payload in ropes.items(): expected['maomi.' + key + '_sha256'] = (8, hashlib.sha256(payload).hexdigest())
    require(metadata == {key: dict(gguf_type=t, value=v) for key, (t, v) in expected.items()}, 'Required metadata mismatch')
    source = model_dir / 'model.safetensors'
    with source.open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; header = json.loads(f.read(n)); source_start = 8+n
    header.pop('__metadata__', None)
    require(len(header) == (290 if pins['architecture'] == 'maomijevqwen2' else 310), 'Source tensor count')
    require(set(tensors) == set(header) | {'maomi.tokenizer', 'rope.cos', 'rope.sin'}, 'Tensor names')
    records = {x['name']: x for x in manifest['tensors']}
    require(len(records) == len(tensors), 'Manifest tensor count')
    for name, row in tensors.items():
        if name in header:
            item = header[name]; lo, hi = item['data_offsets']; shape = item['shape']; kind = 0
            require(item['dtype'] == 'F32', 'Source F32')
            expected_hash = digest(source, source_start+lo, hi-lo)
        elif name == 'maomi.tokenizer':
            shape = [pins['files']['tokenizer.json']['bytes']]; kind = 24
            expected_hash = pins['files']['tokenizer.json']['sha256']
        else:
            shape = [1024, pins['head_dim']]; kind = 0
            expected_hash = hashlib.sha256(ropes[name]).hexdigest()
        require(row['dimensions'] == shape[::-1] and row['ggml_type'] == kind, 'Shape/type: ' + name)
        actual = digest(path, data_start + row['offset'], row['bytes'])
        require(actual == expected_hash, 'Source payload mismatch: ' + name)
        record = records[name]
        require(record['shape'] == shape and record['ggml_type'] == kind and record['offset'] == row['offset']
                and record['bytes'] == row['bytes'] and record['source_byte_sha256'] == expected_hash
                and record['payload_sha256'] == actual, 'Manifest tensor: ' + name)
    return dict(status='PASS', profile=pins['profile'], tensor_count=len(tensors), output=manifest['output'],
                checks=['full source pins', 'independent GGUF parsing', 'exact metadata', 'every tensor shape/type/source bytes', 'actual pinned rotary class bytes'])


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--report', type=Path); a = p.parse_args(); result = verify(a.model_dir)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result))


if __name__ == '__main__': main()
