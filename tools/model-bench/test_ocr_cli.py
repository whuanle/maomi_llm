"""ben OCR CLI regressions; real weights are supplied by the local validation run."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BEN = Path(os.environ.get('MAOMI_BEN', ROOT / 'benchmarks/Maomi.LLM.Benchmarks/bin/Release/net10.0/Maomi.LLM.Benchmarks.dll'))


class OcrCliTests(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run(['dotnet', str(BEN), *map(str, args)], capture_output=True, timeout=600,
                              env={**os.environ, 'DOTNET_TieredCompilation': '0'})

    def test_arguments_fail_before_model_access(self):
        for extra in [('--iterations', '0'), ('--sessions', '65'), ('--warmup', '-1'),
                      ('--mode', 'gpu'), ('--threads', '0'), ('--unknown', '1'),
                      ('--quality', 'unknown'), ('--json', 'second.json'), ('--iterations',)]:
            with self.subTest(extra=extra):
                result = self.invoke('--ocr-model', 'absent.gguf', '--json', 'unused.json', *extra)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn(b'Could not find', result.stderr)

    def test_foreign_assets_are_rejected_and_never_timed_as_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'foreign').mkdir()
            data = b'not-a-gguf'
            (root / 'foreign/model.safetensors').write_bytes(data)
            model = dict(id='foreign', task='ocr', format='safetensors', repo='test/local', revision='test',
                         files=[dict(file='model.safetensors', bytes=len(data), sha256=hashlib.sha256(data).hexdigest())])
            catalog = root / 'catalog.json'
            catalog.write_text(json.dumps(dict(root=str(root), models=[model])), encoding='utf-8')
            output = root / 'output.json'
            result = self.invoke('--ocr-catalog', catalog, '--json', output, '--require-executable', 'true')
            self.assertEqual(result.returncode, 3, result.stderr)
            row = json.loads(output.read_text())['results'][0]
            self.assertEqual(row['assetStatus'], 'verified')
            self.assertEqual(row['status'], 'Unsupported')
            self.assertIsNone(row['loadMs'])
            self.assertIsNone(row['firstInferenceMs'])
            self.assertEqual(row['reservedAfterDispose'], 0)
            self.assertTrue(row['issues'])
            (root / 'foreign/model.safetensors').write_bytes(b'bad-content')
            result = self.invoke('--ocr-catalog', catalog, '--json', output)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(json.loads(output.read_text())['results'][0]['assetStatus'], 'invalid')

    def test_recognition_report_and_pixel_integrity(self):
        model = Path(os.environ.get('MAOMI_OCR_MODEL', ROOT / 'artifacts/models/gguf/rec-f32.gguf'))
        self.assertTrue(model.is_file(), f'Real OCR model required: {model}')
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'report.json'
            result = self.invoke('--ocr-model', model, '--json', output, '--iterations', 2,
                                 '--warmup', 1, '--sessions', 2, '--threads', 1)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(output.read_text())
            self.assertEqual(report['samples'], 4)
            self.assertEqual(len(report['latenciesMs']), 4)
            self.assertEqual(report['qualityCases'], 12)
            self.assertEqual((report['edits'], report['truthCharacters'], report['exact']), (6, 112, 8))
            self.assertEqual(report['ocrMath'], 'Scalar')
            self.assertEqual(report['reservedAfterDispose'], 0)
            self.assertEqual(report['activeSessionsAfterDispose'], 0)
            self.assertEqual(report['activeComputeAfterDispose'], 0)
            self.assertEqual(report['cpuHighWater'], 1)
            self.assertGreater(report['throughputPerSecond'], 0)
            self.assertLessEqual(report['p50Ms'], report['p95Ms'])
            self.assertEqual(report['p99Ms'], max(report['latenciesMs']))
            manifest = json.loads((ROOT / 'tests/fixtures/real-models/ocr/manifest.json').read_text())
            manifest['cases'] = [next(c for c in manifest['cases'] if c['key'] == 'line-0')]
            manifest['cases'][0]['sha256'] = '0' * 64
            # Keep the file root correct: mutate a manifest beside copied real pixels.
            import shutil
            fixture = Path(temporary) / 'fixtures'
            shutil.copytree(ROOT / 'tests/fixtures/real-models/ocr', fixture)
            (fixture / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            output.unlink()
            result = self.invoke('--ocr-model', model, '--fixtures', fixture, '--json', output)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b'SHA256', result.stderr)
            self.assertFalse(output.exists())

    def test_detector_is_not_reported_as_recognition(self):
        model = ROOT / 'artifacts/models/gguf/det320-f32-v2.gguf'
        self.assertTrue(model.is_file(), f'Real detector required: {model}')
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'report.json'
            result = self.invoke('--ocr-model', model, '--json', output, '--iterations', 1)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
