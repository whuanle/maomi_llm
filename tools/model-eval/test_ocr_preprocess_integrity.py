"""Fail-closed oracle input guards must survive optimized Python. Explicit environment only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Integrity(unittest.TestCase):
    def test_corrupted_manifest_and_raw_under_all_optimization_modes(self):
        workspace = Path(__file__).resolve().parents[2]
        generator = workspace / 'tools/model-eval/generate_ocr_preprocess_goldens.py'
        source = workspace / 'artifacts/model-research/ocr'
        original = (source / 'asset-manifest.json').read_bytes()
        entries = json.loads(original)['assets']
        for optimization in ['normal', '-O', 'env']:
            for corrupt in ['manifest', 'raw']:
                with self.subTest(optimization=optimization, corrupt=corrupt), tempfile.TemporaryDirectory(prefix='maomi-ocr-integrity-') as tmp:
                    root = Path(tmp) / 'input'
                    (root / 'ocr/assets').mkdir(parents=True)
                    (root / 'ocr/asset-manifest.json').write_bytes(original + (b' ' if corrupt == 'manifest' else b''))
                    for entry in entries:
                        # Historical manifest is hash-pinned by the tool; route by basename only.
                        name = entry['path'].replace('\\', '/').split('/')[-1]
                        data = (source / 'assets' / name).read_bytes()
                        if corrupt == 'raw' and entry == entries[0]:
                            data = bytes([data[0] ^ 1]) + data[1:]
                        (root / 'ocr/assets' / name).write_bytes(data)
                    output = Path(tmp) / 'output'
                    env = os.environ.copy()
                    env.pop('PYTHONOPTIMIZE', None)
                    if optimization == 'env':
                        env['PYTHONOPTIMIZE'] = '1'
                    cmd = [sys.executable] + (['-O'] if optimization == '-O' else [])
                    run = subprocess.run(cmd + [str(generator), '--assets', str(root), '--output', str(output)], env=env, capture_output=True, text=True)
                    self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)
                    self.assertIn('SHA mismatch', run.stderr)
                    self.assertEqual(run.stdout, '')
                    self.assertFalse(output.exists(), 'Corrupt input created an oracle output')


if __name__ == '__main__':
    unittest.main()
