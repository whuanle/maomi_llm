"""Independent GGUF0.19/NumPy readback. Does not import the exporter or run inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import gguf


def require(condition, message):
    """Integrity checks must survive -O, -OO and PYTHONOPTIMIZE."""
    if not condition:
        raise ValueError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, required=True); p.add_argument('--derived-dir', type=Path, required=True)
    p.add_argument('--evidence-dir', type=Path, required=True); p.add_argument('--manifest', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); records = json.loads(a.manifest.read_text(encoding='utf8'))['models']; result = []
    require(len(records) == 2, 'Integrity check failed: len(records) == 2')
    for row in records:
        original_path = a.source_dir / row['source']; derived_path = a.derived_dir / row['path']
        for path, length, sha in [(original_path, row['source_bytes'], row['source_sha256']), (derived_path, row['bytes'], row['sha256'])]:
            b = path.read_bytes(); require(len(b) == length and hashlib.sha256(b).hexdigest() == sha, str(path))
        old = gguf.GGUFReader(str(original_path)); new = gguf.GGUFReader(str(derived_path))
        text = lambda r, k: r.fields[k].contents()
        kind = 'det320' if '.det320.' in row['profile'] else 'det640'
        plan_bytes = (a.evidence_dir / f'{kind}-static-plan.json').read_bytes(); plan = json.loads(plan_bytes)
        static_path = a.evidence_dir / f'{kind}-static.onnx'
        require(hashlib.sha256(static_path.read_bytes()).hexdigest() == plan['static_sha256'], "Integrity check failed: hashlib.sha256(static_path.read_bytes()).hexdigest() == plan['static_sha256']")
        require(hashlib.sha256(plan_bytes).hexdigest() == row['plan_sha256'], "Integrity check failed: hashlib.sha256(plan_bytes).hexdigest() == row['plan_sha256']")
        require(text(old, 'maomi.execution_plan').encode() == plan_bytes == text(new, 'maomi.execution_plan').encode(), "Integrity check failed: text(old, 'maomi.execution_plan').encode() == plan_bytes == text(new, 'maomi.execution_plan').encode()")
        require(text(old, 'maomi.source_sha256') == text(new, 'maomi.source_sha256') == plan['static_sha256'], "Integrity check failed: text(old, 'maomi.source_sha256') == text(new, 'maomi.source_sha256') == plan['static_sha256']")
        require(text(new, 'maomi.profile') == row['profile'] and new.fields['maomi.schema_version'].contents() == 2, "Integrity check failed: text(new, 'maomi.profile') == row['profile'] and new.fields['maomi.schema_version'].contents() == 2")
        require(text(old, 'maomi.profile') == row['profile'].replace('.v2', '.v1'), "Integrity check failed: text(old, 'maomi.profile') == row['profile'].replace('.v2', '.v1')")
        empty_name = 'p2o.helper.constant.141'
        empty = json.loads(text(new, 'maomi.empty_constants'))
        require(empty == {empty_name: {'dtype': 'float32', 'logical_shape': [0]}}, "Integrity check failed: empty == {empty_name: {'dtype': 'float32', 'logical_shape': [0]}}")
        require(hashlib.sha256(text(new, 'maomi.empty_constants').encode()).hexdigest() == row['empty_constants_sha256'], "Integrity check failed: hashlib.sha256(text(new, 'maomi.empty_constants').encode()).hexdigest() == row['empty_constants_sha256']")
        old_map = json.loads(text(old, 'maomi.tensor_map')); new_map = json.loads(text(new, 'maomi.tensor_map'))
        require(hashlib.sha256(text(new, 'maomi.tensor_map').encode()).hexdigest() == row['tensor_map_sha256'], "Integrity check failed: hashlib.sha256(text(new, 'maomi.tensor_map').encode()).hexdigest() == row['tensor_map_sha256']")
        old_tensors = {t.name: t for t in old.tensors}; new_tensors = {t.name: t for t in new.tensors}
        require(len(old_tensors) == 203 and len(new_tensors) == 202, 'Integrity check failed: len(old_tensors) == 203 and len(new_tensors) == 202')
        require(set(new_tensors) == set(old_tensors) - {'t137'}, "Integrity check failed: set(new_tensors) == set(old_tensors) - {'t137'}")
        constants = np.load(a.evidence_dir / f'{kind}-static-constants.npz', allow_pickle=False)
        require(set(constants.files) == set(plan['constants']) == set(old_map) == set(new_map), "Integrity check failed: set(constants.files) == set(plan['constants']) == set(old_map) == set(new_map)")
        elements = 0
        for name, spec in plan['constants'].items():
            array = constants[name]; raw = array.tobytes(order='C')
            require(array.dtype == np.dtype('<f4') and list(array.shape) == spec['shape'], "Integrity check failed: array.dtype == np.dtype('<f4') and list(array.shape) == spec['shape']")
            require(hashlib.sha256(raw).hexdigest() == spec['sha256'], name)
            if name == empty_name:
                require(array.size == 0 and spec['shape'] == [0], "Integrity check failed: array.size == 0 and spec['shape'] == [0]")
                require(old_map[name] == {'tensor': 't137', 'logical_shape': [0], 'source_dtype': 'float32'}, "Integrity check failed: old_map[name] == {'tensor': 't137', 'logical_shape': [0], 'source_dtype': 'float32'}")
                require(new_map[name] == {'empty_metadata': name, 'logical_shape': [0], 'source_dtype': 'float32'}, "Integrity check failed: new_map[name] == {'empty_metadata': name, 'logical_shape': [0], 'source_dtype': 'float32'}")
                continue
            require(new_map[name] == old_map[name], name)
            before = old_tensors[old_map[name]['tensor']]; after = new_tensors[new_map[name]['tensor']]
            require(before.tensor_type == after.tensor_type == 0 and all(d > 0 for d in after.shape), 'Integrity check failed: before.tensor_type == after.tensor_type == 0 and all(d > 0 for d in after.shape)')
            require(list(before.shape) == list(after.shape) == list(reversed(spec['shape'] or [1])), "Integrity check failed: list(before.shape) == list(after.shape) == list(reversed(spec['shape'] or [1]))")
            require(before.data.tobytes() == after.data.tobytes() == raw, name)
            elements += array.size
        result.append({'profile': row['profile'], 'nonempty_tensors': 202, 'nonempty_elements_bit_identical': elements,
                       'typed_empty_roi': 1, 'plan_utf8_bit_identical': True, 'source_static_onnx_sha_verified': True, 'derived_sha256': row['sha256'], 'discrepancies': 0})
    a.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8'); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
