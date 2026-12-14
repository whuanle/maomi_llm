"""Real-file offline integrity regressions; no inference or Runtime build.

Run with the pinned GGUF/NumPy Python. --trace-python selects the existing pinned
ONNX diagnostic environment. Every write is under a fresh TemporaryDirectory.
--tool-root optionally tests the archived pre-fix scripts to reproduce the red.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
OPTIONS = None
MODES = [('normal', [], None), ('dash-O', ['-O'], None), ('environment', [], '1')]


class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='maomi-tool-integrity-')
        cls.directory = Path(cls.temporary.name)
        cls.models = OPTIONS.models.resolve()
        cls.research = OPTIONS.research.resolve()
        cls.manifest = ROOT / 'tools/model-export/ocr-det-v2-assets.json'
        cls.counter = 0

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def fresh(self, name):
        type(self).counter += 1
        path = self.directory / f'{self.counter}-{name}'
        path.mkdir()
        return path

    def tool(self, name):
        if OPTIONS.tool_root:
            return OPTIONS.tool_root / name
        return ROOT / ('tools/model-eval' if name == 'trace_ocr_numeric.py' else 'tools/model-export') / name

    def invoke(self, name, arguments, mode):
        _, flags, optimize = mode
        env = os.environ.copy()
        env.pop('PYTHONOPTIMIZE', None)
        if optimize is not None:
            env['PYTHONOPTIMIZE'] = optimize
        python = str(OPTIONS.trace_python) if name == 'trace_ocr_numeric.py' else sys.executable
        return subprocess.run([python, *flags, str(self.tool(name)), *map(str, arguments)], env=env,
                              capture_output=True, text=True, timeout=180)

    def rejected(self, result, output, message):
        self.assertNotEqual(0, result.returncode, f'Corrupt input accepted: {result.stdout}')
        self.assertIn(message, result.stderr)
        self.assertEqual('', result.stdout.strip(), 'A rejected input printed a misleading success report')
        self.assertFalse(output.exists(), f'Rejected input created output: {output}')

    @staticmethod
    def corrupt(source, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        with destination.open('r+b') as stream:
            stream.seek(-1, 2)
            last = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([last[0] ^ 1]))

    def test_corrupt_source_export_rejected(self):
        base = self.fresh('source')
        self.corrupt(self.models / 'gguf/det320-f32.gguf', base / 'det320-f32.gguf')
        shutil.copyfile(self.models / 'gguf/det640-f32.gguf', base / 'det640-f32.gguf')
        for mode in MODES:
            with self.subTest(mode=mode[0]):
                run = self.fresh(mode[0]); output = run / 'derived'
                result = self.invoke('export_ocr_det_v2.py', ['--source-dir', base, '--output-dir', output,
                                     '--manifest', run / 'manifest.json'], mode)
                self.rejected(result, output, 'Unfrozen source')
                self.assertFalse((run / 'manifest.json').exists())

    def test_corrupt_derived_readback_rejected_even_with_updated_self_hash(self):
        base = self.fresh('derived')
        file = base / 'det320-f32-v2.gguf'
        self.corrupt(self.models / 'gguf/det320-f32-v2.gguf', file)
        manifest = json.loads(self.manifest.read_text(encoding='utf8'))
        for update_self_hash in [False, True]:
            contract = self.manifest
            if update_self_hash:
                manifest['models'][0]['sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
                contract = base / 'updated-manifest.json'
                contract.write_text(json.dumps(manifest), encoding='utf8')
            for mode in MODES:
                with self.subTest(mode=mode[0], updated_hash=update_self_hash):
                    output = self.fresh(mode[0]) / 'readback.json'
                    result = self.invoke('verify_ocr_det_v2.py', ['--source-dir', self.models / 'gguf', '--derived-dir', base,
                                         '--evidence-dir', self.research / 'ocr', '--manifest', contract, '--output', output], mode)
                    self.rejected(result, output, 'ValueError')

    def test_trace_all_three_input_pins_rejected(self):
        names = ['det320-static.onnx', 'det320-static-plan.json', 'reference-binary/12.f32']
        for corrupt_name in names:
            base = self.fresh('trace-input')
            for name in names:
                target = base / name; target.parent.mkdir(parents=True, exist_ok=True)
                if name == corrupt_name:
                    self.corrupt(self.research / 'ocr' / name, target)
                else:
                    shutil.copyfile(self.research / 'ocr' / name, target)
            for mode in MODES:
                with self.subTest(mode=mode[0], pin=corrupt_name):
                    output = self.fresh(mode[0]) / 'oracle'
                    result = self.invoke('trace_ocr_numeric.py', ['--research-root', base, '--csharp-trace', base / 'unused',
                                         '--output-dir', output, '--optimization', 'all'], mode)
                    self.rejected(result, output, 'ValueError')

    def test_positive_ocr_export_and_independent_readback_identical(self):
        pins = {'det320-f32-v2.gguf': '322b0c2258183b46d3ce9425c082e0a87206a69c20ee10f635800961db6716a3',
                'det640-f32-v2.gguf': '25ff5824f2645e3a4f44338a9b3cfbb6a93ec064651f58ae87390e3089ab3a49'}
        for mode in MODES:
            with self.subTest(mode=mode[0]):
                base = self.fresh(mode[0]); derived = base / 'models'
                result = self.invoke('export_ocr_det_v2.py', ['--source-dir', self.models / 'gguf', '--output-dir', derived,
                                     '--manifest', base / 'manifest.json'], mode)
                self.assertEqual(0, result.returncode, result.stderr)
                for name, pin in pins.items():
                    self.assertEqual(pin, hashlib.sha256((derived / name).read_bytes()).hexdigest())
                output = base / 'readback.json'
                result = self.invoke('verify_ocr_det_v2.py', ['--source-dir', self.models / 'gguf', '--derived-dir', derived,
                                     '--evidence-dir', self.research / 'ocr', '--manifest', self.manifest, '--output', output], mode)
                self.assertEqual(0, result.returncode, result.stderr)
                rows = json.loads(output.read_text(encoding='utf8'))
                self.assertEqual([202, 202], [r['nonempty_tensors'] for r in rows])
                self.assertEqual([1171492, 1171492], [r['nonempty_elements_bit_identical'] for r in rows])
                self.assertEqual([0, 0], [r['discrepancies'] for r in rows])

    def test_minilm_corrupt_source_and_f32_tensor_rejected(self):
        source = self.models / 'embedding'
        corrupt_source = self.fresh('minilm-source')
        for name in ['model.safetensors', 'config.json', 'tokenizer.json', 'vocab.txt', 'README.md']:
            if name == 'model.safetensors': self.corrupt(source / name, corrupt_source / name)
            else: shutil.copyfile(source / name, corrupt_source / name)
        corrupt_gguf = self.fresh('minilm-gguf')
        for precision in ['f32', 'f16', 'q8_0']:
            name = f'minilm-l6-v2-{precision}.gguf'
            if precision == 'f32': self.corrupt(self.models / 'gguf' / name, corrupt_gguf / name)
            else: shutil.copyfile(self.models / 'gguf' / name, corrupt_gguf / name)
        for mode in MODES:
            for bad_source in [True, False]:
                with self.subTest(mode=mode[0], bad_source=bad_source):
                    output = self.fresh(mode[0]) / 'readback.json'
                    result = self.invoke('verify_minilm_gguf.py', ['--model-dir', corrupt_source if bad_source else source,
                                         '--gguf-dir', self.models / 'gguf' if bad_source else corrupt_gguf, '--output', output], mode)
                    self.rejected(result, output, 'ValueError')

    def test_minilm_positive_three_precisions(self):
        for mode in MODES:
            with self.subTest(mode=mode[0]):
                output = self.fresh(mode[0]) / 'readback.json'
                result = self.invoke('verify_minilm_gguf.py', ['--model-dir', self.models / 'embedding',
                                     '--gguf-dir', self.models / 'gguf', '--output', output], mode)
                self.assertEqual(0, result.returncode, result.stderr)
                rows = json.loads(output.read_text(encoding='utf8'))
                self.assertEqual(['f32', 'f16', 'q8_0'], [r['precision'] for r in rows])
                self.assertEqual([103, 103, 103], [r['tensors'] for r in rows])
                self.assertEqual([22713216] * 3, [r['elements'] for r in rows])
                self.assertEqual([0, 0, 0], [r['discrepancies'] for r in rows])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, default=ROOT / 'artifacts/models')
    parser.add_argument('--research', type=Path, default=ROOT / 'artifacts/model-research')
    parser.add_argument('--trace-python', type=Path, default=ROOT / 'artifacts/model-research/venv/Scripts/python.exe')
    parser.add_argument('--tool-root', type=Path)
    OPTIONS, remaining = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)

