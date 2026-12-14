"""Deterministic, offline GGUF representation repair; no inference dependencies.

The two original v1 research files contain one illegal zero physical extent. Keep
all nonempty tensor names/offsets/bytes and the exact original plan UTF8, moving
only its known empty Resize ROI to typed metadata. Never overwrites an output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

PINS = {
    'det320': (4924000, '2fdd3a1272b98c4032e61a59f315bd81c04888e0874f81b00a3862e30f982b5c'),
    'det640': (4924160, 'c7d6b88718477de911c3cc83cc403627811778809219d3a6dabab65e90df3fd4'),
}
EMPTY = 'p2o.helper.constant.141'


def require(condition, message):
    """Integrity checks must survive -O, -OO and PYTHONOPTIMIZE."""
    if not condition:
        raise ValueError(message)


def export(source: Path, destination: Path, kind: str):
    raw = source.read_bytes()
    require((len(raw), hashlib.sha256(raw).hexdigest()) == PINS[kind], 'Unfrozen source')
    cursor = 0

    def take(fmt):
        nonlocal cursor
        value = struct.unpack_from('<' + fmt, raw, cursor)[0]
        cursor += struct.calcsize('<' + fmt)
        return value

    def string():
        nonlocal cursor
        n = take('Q'); value = raw[cursor:cursor+n].decode('utf8'); cursor += n
        return value

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            subtype = take('I'); return [value(subtype) for _ in range(take('Q'))]
        return take({0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[t])

    require(raw[:8] == b'GGUF\x03\0\0\0', "Integrity check failed: raw[:8] == b'GGUF\\x03\\0\\0\\0'")
    cursor = 8; tensor_count = take('Q'); metadata_count = take('Q')
    metadata = []; decoded = {}
    for _ in range(metadata_count):
        start = cursor; key = string(); decoded[key] = value(take('I')); metadata.append((key, raw[start:cursor]))
    tensors = []; removed = 0
    for _ in range(tensor_count):
        start = cursor; name = string(); shape = [take('Q') for _ in range(take('I'))]; encoding = take('I'); offset = take('Q')
        if name == 't137':
            require(shape == [0] and encoding == 0, 'Unexpected empty physical tensor')
            removed += 1
        else:
            require(shape and all(d > 0 for d in shape), 'Integrity check failed: shape and all(d > 0 for d in shape)')
            tensors.append(raw[start:cursor])
    require(tensor_count == 203 and removed == 1, 'Integrity check failed: tensor_count == 203 and removed == 1')
    alignment = decoded.get('general.alignment', 32)
    old_data = (cursor + alignment - 1) // alignment * alignment
    mapping = json.loads(decoded['maomi.tensor_map'])
    require(mapping[EMPTY] == {'tensor': 't137', 'logical_shape': [0], 'source_dtype': 'float32'}, "Integrity check failed: mapping[EMPTY] == {'tensor': 't137', 'logical_shape': [0], 'source_dtype': 'float32'}")
    mapping[EMPTY] = {'empty_metadata': EMPTY, 'logical_shape': [0], 'source_dtype': 'float32'}
    empty = {EMPTY: {'dtype': 'float32', 'logical_shape': [0]}}
    compact = lambda x: json.dumps(x, separators=(',', ':'), ensure_ascii=False)
    encode_string = lambda x: struct.pack('<Q', len(x.encode('utf8'))) + x.encode('utf8')
    encode_entry = lambda k, x: encode_string(k) + struct.pack('<I', 8) + encode_string(x)
    replacements = {
        'maomi.profile': f'maomi.ppocrv4.{kind}.f32.v2',
        'general.name': f'maomi.ppocrv4.{kind}.f32.v2',
        'maomi.tensor_map': compact(mapping),
    }
    entries = [encode_entry(k, replacements[k]) if k in replacements else wire for k, wire in metadata]
    require('maomi.schema_version' not in decoded and 'maomi.empty_constants' not in decoded, "Integrity check failed: 'maomi.schema_version' not in decoded and 'maomi.empty_constants' not in decoded")
    entries += [encode_string('maomi.schema_version') + struct.pack('<II', 4, 2), encode_entry('maomi.empty_constants', compact(empty))]
    header = b'GGUF\x03\0\0\0' + struct.pack('<QQ', len(tensors), len(entries)) + b''.join(entries) + b''.join(tensors)
    result = header + bytes((-len(header)) % alignment) + raw[old_data:]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as out:
        out.write(result)
    return {'profile': replacements['maomi.profile'], 'path': destination.name, 'bytes': len(result), 'sha256': hashlib.sha256(result).hexdigest(),
            'source': source.name, 'source_bytes': len(raw), 'source_sha256': PINS[kind][1],
            'plan_sha256': hashlib.sha256(decoded['maomi.execution_plan'].encode()).hexdigest(),
            'tensor_map_sha256': hashlib.sha256(compact(mapping).encode()).hexdigest(),
            'empty_constants_sha256': hashlib.sha256(compact(empty).encode()).hexdigest(), 'physical_tensors': 202, 'typed_empty_constants': 1}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, required=True); p.add_argument('--output-dir', type=Path, required=True); p.add_argument('--manifest', type=Path, required=True)
    a = p.parse_args()
    records = [export(a.source_dir / f'{kind}-f32.gguf', a.output_dir / f'{kind}-f32-v2.gguf', kind) for kind in PINS]
    with a.manifest.open('x', encoding='utf8') as out:
        json.dump({'schema': 1, 'derivation': 'only-frozen-empty-ROI-to-typed-metadata; preserve-exact-plan-and-nonempty-F32-payload', 'models': records}, out, indent=2); out.write('\n')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
