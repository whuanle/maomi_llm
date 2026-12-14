"""Offline numerical diagnosis only. No code in Runtime imports or launches this.

Compare frozen det320/page0 raw C# per-node traces with independent ORT outputs.
The input, static model and plan identities are pinned; output directories must
be new. This exposed the F32 spatial GlobalAveragePool accumulation association.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort


def require(condition, message):
    """Integrity checks must survive -O, -OO and PYTHONOPTIMIZE."""
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--research-root', type=Path, required=True); p.add_argument('--csharp-trace', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True); p.add_argument('--optimization', choices=['all', 'disabled'], required=True)
    a = p.parse_args(); root = a.research_root
    model_path = root / 'det320-static.onnx'; plan_path = root / 'det320-static-plan.json'; input_path = root / 'reference-binary/12.f32'
    require(sha(model_path) == 'c4cae5448ebc968c16f7f372283b5fc28c32b1b4fdea1571e19943c613859d50', "Integrity check failed: sha(model_path) == 'c4cae5448ebc968c16f7f372283b5fc28c32b1b4fdea1571e19943c613859d50'")
    require(sha(plan_path) == 'f523b36a1e54d1150f7444fb221188def50cfc20849b7baa762340af82f304b3', "Integrity check failed: sha(plan_path) == 'f523b36a1e54d1150f7444fb221188def50cfc20849b7baa762340af82f304b3'")
    require(sha(input_path) == 'ba3a11b11b47ac608d80a4e9521a5673a07fcb3852eb68df0a6b938e84849b73', "Integrity check failed: sha(input_path) == 'ba3a11b11b47ac608d80a4e9521a5673a07fcb3852eb68df0a6b938e84849b73'")
    plan = json.loads(plan_path.read_bytes()); model = onnx.load(model_path); model.graph.ClearField('output')
    for node in plan['nodes']:
        for name, shape in zip(node['outputs'], node['output_shapes']):
            model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))
    options = ort.SessionOptions(); options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL if a.optimization == 'all' else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
    values = session.run(None, {'x': np.fromfile(input_path, dtype='<f4').reshape(1, 3, 320, 320)})
    a.output_dir.mkdir(parents=True, exist_ok=False); rows = []
    by_output = {n['outputs'][0]: n['index'] for n in plan['nodes']}
    for index, (node, expected) in enumerate(zip(plan['nodes'], values)):
        trace_path = a.csharp_trace / f'{index:03}.f32'; actual = np.fromfile(trace_path, dtype='<f4').reshape(expected.shape)
        oracle_path = a.output_dir / f'{index:03}.f32'; expected.tofile(oracle_path)
        row = {'index': index, 'name': node['name'], 'op': node['op'], 'shape': list(expected.shape),
               'csharp_sha256': sha(trace_path), 'oracle_sha256': sha(oracle_path),
               'max_abs': float(np.abs(expected - actual).max()), 'mean_abs': float(np.abs(expected - actual).mean())}
        if node['op'] == 'GlobalAveragePool':
            source = values[by_output[node['inputs'][0]]].reshape(expected.shape[1], -1)
            sequential = np.zeros(expected.shape[1], dtype=np.float32)
            for spatial in source.T:
                sequential += spatial
            sequential /= source.shape[1]
            row['source_f32_sequential_max_abs'] = float(np.abs(sequential - expected.ravel()).max())
            row['source_f64_mean_max_abs'] = float(np.abs(source.mean(axis=1, dtype=np.float64).astype(np.float32) - expected.ravel()).max())
        rows.append(row)
    frozen = np.fromfile(root / 'reference-binary/13.f32', dtype='<f4')
    report = {'model_sha256': sha(model_path), 'plan_sha256': sha(plan_path), 'input_sha256': sha(input_path),
              'onnx': onnx.__version__, 'onnxruntime': ort.__version__, 'numpy': np.__version__, 'optimization': a.optimization,
              'oracle_vs_original_frozen_max_abs': float(np.abs(values[-1].ravel() - frozen).max()), 'nodes': rows}
    (a.output_dir / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: v for k, v in report.items() if k != 'nodes'}, indent=2))


if __name__ == '__main__':
    main()
