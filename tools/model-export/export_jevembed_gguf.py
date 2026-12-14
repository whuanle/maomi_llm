"""Offline, pinned JevEmbed F32 GGUF-v3 export. No quantization or network access."""
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import math
import os
from pathlib import Path
import struct
import tempfile

PINS = Path(__file__).with_name('jevembed_source.json')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def check_sources(model_dir, spec):
    for name, expected in spec['versions'].items():
        if importlib.metadata.version(name) != expected:
            raise ValueError('Version mismatch: ' + name)
    for name, pin in spec['files'].items():
        path = model_dir / name
        if path.stat().st_size != pin['bytes'] or sha256(path) != pin['sha256']:
            raise ValueError('Source integrity: ' + str(path))
    import transformers
    package = Path(transformers.__file__).parent
    for name, pin in spec['implementation_files'].items():
        if sha256(package / name) != pin:
            raise ValueError('Implementation integrity: ' + name)


def rope_bytes(model_dir, spec):
    """Invoke the actual pinned reference classes, not a rewritten formula."""
    import torch
    from transformers import AutoConfig
    torch.set_num_threads(2)
    if spec['architecture'] == 'maomijevqwen2':
        module_spec = importlib.util.spec_from_file_location('pinned_jev_qwen2', model_dir / 'modeling.py')
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        rotary = module.Qwen2RotaryEmbedding(spec['head_dim'], max_position_embeddings=1024, base=1000000)
        cos, sin = rotary(torch.zeros(1, dtype=torch.float32), seq_len=1024)
    else:
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
        config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
        rotary = Qwen3RotaryEmbedding(config=config, device='cpu')
        cos, sin = rotary(torch.zeros(1, dtype=torch.float32), torch.arange(1024).reshape(1, -1))
    return {name: value.detach().contiguous().numpy().astype('<f4', copy=False).tobytes()
            for name, value in [('rope.cos', cos), ('rope.sin', sin)]}


def string(value):
    value = value.encode('utf8')
    return struct.pack('<Q', len(value)) + value


def safetensor_header(path):
    with path.open('rb') as f:
        length = struct.unpack('<Q', f.read(8))[0]
        if length > 1024 * 1024:
            raise ValueError('Unbounded safetensors header')
        header = json.loads(f.read(length))
    tensors = {k: v for k, v in header.items() if k != '__metadata__'}
    previous = 0
    for name, item in sorted(tensors.items(), key=lambda x: x[1]['data_offsets'][0]):
        lo, hi = item['data_offsets']
        if item['dtype'] != 'F32' or lo != previous or hi - lo != math.prod(item['shape']) * 4:
            raise ValueError('Unexpected tensor schema: ' + name)
        previous = hi
    if previous + length + 8 != path.stat().st_size:
        raise ValueError('Safetensors payload length')
    return length + 8, tensors


def metadata(model_dir, spec, blobs):
    return {
        'general.architecture': (8, spec['architecture']), 'general.name': (8, spec['profile']),
        'general.license': (8, 'apache-2.0'), 'general.alignment': (4, 32),
        'maomi.profile': (8, spec['profile']), 'maomi.schema_version': (4, 1),
        'maomi.max_tokens': (4, 1024), 'maomi.pooling': (8, spec['pooling']),
        'maomi.causal': (7, spec['causal']),
        'maomi.config': (8, json.dumps(json.loads((model_dir / 'config.json').read_bytes()), separators=(',', ':'))),
        **{'maomi.' + key + '_sha256': (8, spec['files'][file]['sha256']) for key, file in
           [('source', 'model.safetensors'), ('config', 'config.json'), ('tokenizer', 'tokenizer.json')]},
        **{'maomi.' + key + '_sha256': (8, hashlib.sha256(value).hexdigest()) for key, value in blobs.items()},
    }


def write_gguf(target, model_dir, spec, blobs):
    """Payload copy is bounded to 8 MiB; learned tensors are never converted."""
    source = model_dir / 'model.safetensors'
    base, header = safetensor_header(source)
    expected = 290 if spec['architecture'] == 'maomijevqwen2' else 310
    if len(header) != expected:
        raise ValueError('Learned tensor count')
    rows = []
    offset = 0
    for name, item in sorted(header.items()):
        offset = (offset + 31) // 32 * 32
        lo, hi = item['data_offsets']
        rows.append(dict(name=name, shape=item['shape'], ggml_type=0, dtype='F32',
                         offset=offset, bytes=hi-lo, source_offset=base+lo))
        offset += hi-lo
    for name, data in [('maomi.tokenizer', (model_dir / 'tokenizer.json').read_bytes()), *blobs.items()]:
        offset = (offset + 31) // 32 * 32
        shape = [len(data)] if name == 'maomi.tokenizer' else [1024, spec['head_dim']]
        rows.append(dict(name=name, shape=shape, ggml_type=24 if name == 'maomi.tokenizer' else 0,
                         dtype='I8' if name == 'maomi.tokenizer' else 'F32', offset=offset, bytes=len(data), data=data))
        offset += len(data)
    meta = metadata(model_dir, spec, blobs)
    with target.open('wb') as out, source.open('rb') as src:
        out.write(struct.pack('<4sIQQ', b'GGUF', 3, len(rows), len(meta)))
        for key, (kind, value) in meta.items():
            out.write(string(key)); out.write(struct.pack('<I', kind))
            out.write(string(value) if kind == 8 else struct.pack('<I', value) if kind == 4 else struct.pack('<?', value))
        for row in rows:
            out.write(string(row['name'])); out.write(struct.pack('<I', len(row['shape'])))
            out.write(struct.pack('<' + 'Q' * len(row['shape']), *reversed(row['shape'])))
            out.write(struct.pack('<IQ', row['ggml_type'], row['offset']))
        out.write(b'\0' * (-out.tell() % 32)); data_start = out.tell()
        for row in rows:
            out.write(b'\0' * (data_start + row['offset'] - out.tell()))
            h = hashlib.sha256()
            if 'data' in row:
                out.write(row['data']); h.update(row.pop('data'))
            else:
                src.seek(row['source_offset']); remaining = row['bytes']
                while remaining:
                    block = src.read(min(remaining, 8 * 1024 * 1024))
                    if not block: raise ValueError('Unexpected source EOF')
                    out.write(block); h.update(block); remaining -= len(block)
            row['source_byte_sha256'] = row['payload_sha256'] = h.hexdigest()
        out.flush(); os.fsync(out.fileno())
    return {'schema_version': 1, 'profile': spec['profile'], 'architecture': spec['architecture'],
            'metadata': {key: {'gguf_type': kind, 'value': val} for key, (kind, val) in meta.items()},
            'source': spec, 'gguf_data_start': data_start, 'tensors': rows,
            'output': {'file': 'jevembed-f32.gguf', 'bytes': target.stat().st_size, 'sha256': sha256(target)}}


def install_same_or_new(temp, final):
    if final.exists():
        if final.stat().st_size != temp.stat().st_size or sha256(final) != sha256(temp):
            raise FileExistsError('Refuse to overwrite different asset: ' + str(final))
        temp.unlink()
    else:
        # Hard-link installation is atomic and fails if another writer wins.
        os.link(temp, final); temp.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id', choices=['jevembed-kalm-mini', 'jevembed-qwen3-0.6b'], required=True)
    p.add_argument('--root', type=Path, default=Path('G:/models/maomi-bench'))
    args = p.parse_args(); model_dir = args.root / args.model_id
    spec = json.loads(PINS.read_text(encoding='utf8'))['models'][args.model_id]
    check_sources(model_dir, spec)
    output = model_dir / 'maomi'; output.mkdir(exist_ok=True)
    temporary = []
    try:
        for suffix in ['.gguf', '.json']:
            fd, name = tempfile.mkstemp(prefix='.jevembed-', suffix=suffix, dir=output)
            os.close(fd); temporary.append(Path(name))
        manifest = write_gguf(temporary[0], model_dir, spec, rope_bytes(model_dir, spec))
        temporary[1].write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
        # Preflight both destinations before installing either.
        destinations = [output / 'jevembed-f32.gguf', output / 'jevembed-f32.manifest.json']
        for temp, final in zip(temporary, destinations):
            if final.exists() and sha256(temp) != sha256(final):
                raise FileExistsError('Refuse to overwrite different asset: ' + str(final))
        for temp, final in zip(temporary, destinations): install_same_or_new(temp, final)
        print(json.dumps(manifest['output']))
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
