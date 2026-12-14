"""Small payload, corruption and immutable-install checks; no model download/forward."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


writer = load('export_jevembed_gguf')
reader = load('verify_jevembed_gguf')
oracle_spec = importlib.util.spec_from_file_location('jevembed_reference_test',
    Path(__file__).resolve().parent.parent / 'model-eval/jevembed_reference.py')
oracle = importlib.util.module_from_spec(oracle_spec); oracle_spec.loader.exec_module(oracle)


class JevEmbedExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self): self.temp.cleanup()

    def fixture(self):
        payload = b''.join(struct.pack('<f', i+.25) for i in range(290))
        header = {f't{i:03}': {'dtype': 'F32', 'shape': [1, 1], 'data_offsets': [4*i, 4*i+4]}
                  for i in range(290)}
        encoded = json.dumps(header).encode()
        (self.root/'model.safetensors').write_bytes(struct.pack('<Q', len(encoded))+encoded+payload)
        (self.root/'tokenizer.json').write_bytes(b'{"unicode":"\xc3\xa9"}')
        (self.root/'config.json').write_bytes(b'{"hidden_size":64}')
        pins = {f: {'sha256': writer.sha256(self.root/f), 'bytes': (self.root/f).stat().st_size}
                for f in ['model.safetensors', 'tokenizer.json', 'config.json']}
        spec = dict(architecture='maomijevqwen2', profile='test.f32.v1', pooling='mean', causal=False,
                    head_dim=64, files=pins)
        blobs = {'rope.cos': struct.pack('<f', 1)*65536, 'rope.sin': b'\0'*262144}
        output = self.root/'tiny.gguf'
        manifest = writer.write_gguf(output, self.root, spec, blobs)
        return output, manifest, payload

    def test_every_original_payload_readback_and_axes(self):
        output, manifest, payload = self.fixture()
        metadata, tensors, base = reader.read_gguf(output)
        self.assertEqual(metadata, manifest['metadata']); self.assertEqual(len(tensors), 293)
        with output.open('rb') as f:
            for i in range(290):
                row = tensors[f't{i:03}']; f.seek(base+row['offset'])
                self.assertEqual(f.read(row['bytes']), payload[4*i:4*i+4])
                self.assertEqual(row['dimensions'], [1, 1])
            for name in ['rope.cos', 'rope.sin']: self.assertEqual(tensors[name]['dimensions'], [64, 1024])
            self.assertEqual(tensors['maomi.tokenizer']['ggml_type'], 24)
        self.assertEqual(reader.digest(output), manifest['output']['sha256'])

    def test_reject_truncated_payload(self):
        output, _, _ = self.fixture()
        with output.open('r+b') as f: f.truncate(output.stat().st_size-1)
        with self.assertRaisesRegex(ValueError, 'outside file'): reader.read_gguf(output)

    def test_reject_appended_payload(self):
        output, _, _ = self.fixture()
        with output.open('ab') as f: f.write(b'\0')
        with self.assertRaisesRegex(ValueError, 'trailing'): reader.read_gguf(output)

    def test_source_offset_corruption_rejected(self):
        path = self.root/'bad.safetensors'
        h = json.dumps({'t': {'dtype': 'F32', 'shape': [1], 'data_offsets': [1, 5]}}).encode()
        path.write_bytes(struct.pack('<Q', len(h))+h+b'12345')
        with self.assertRaisesRegex(ValueError, 'schema'): writer.safetensor_header(path)

    def test_payload_corruption_changes_independent_hash(self):
        output, manifest, _ = self.fixture(); _, tensors, base = reader.read_gguf(output)
        record = manifest['tensors'][0]
        with output.open('r+b') as f:
            f.seek(base+tensors[record['name']]['offset']); f.write(b'X')
        self.assertNotEqual(reader.digest(output, base+record['offset'], record['bytes']), record['payload_sha256'])

    def test_immutable_atomic_install(self):
        final = self.root/'final'; a = self.root/'a'; b = self.root/'b'; c = self.root/'c'
        a.write_bytes(b'first'); writer.install_same_or_new(a, final)
        b.write_bytes(b'first'); writer.install_same_or_new(b, final)
        self.assertFalse(a.exists()); self.assertFalse(b.exists())
        c.write_bytes(b'second')
        with self.assertRaises(FileExistsError): writer.install_same_or_new(c, final)
        self.assertEqual(final.read_bytes(), b'first'); self.assertEqual(c.read_bytes(), b'second')

    def test_reader_rejects_bad_magic(self):
        path = self.root/'bad.gguf'; path.write_bytes(b'XXXX'+struct.pack('<IQQ', 3, 0, 0))
        with self.assertRaisesRegex(ValueError, 'header'): reader.read_gguf(path)

    def test_malformed_offsets_rejected_before_unbounded_padding_read(self):
        class GuardedStream(io.BytesIO):
            def read(self, size=-1):
                if size < 0 or size > 1024 * 1024:
                    raise AssertionError('Reader attempted an unbounded allocation')
                return super().read(size)

        for offset, message in [(2**64-32, 'outside file'), (64, 'Noncanonical')]:
            with self.subTest(offset=offset):
                name = b't'
                data = (struct.pack('<4sIQQ', b'GGUF', 3, 1, 0)
                        + struct.pack('<Q', len(name)) + name
                        + struct.pack('<IQIQ', 1, 1, 0, offset))
                data += b'\0' * (-len(data) % 32)
                # A real in-file sparse gap is also rejected, not just out-of-file offsets.
                data += b'\0' * (offset+4 if offset == 64 else 4)

                class GuardedPath:
                    def stat(self): return SimpleNamespace(st_size=len(data))
                    def open(self, mode): return GuardedStream(data)

                with self.assertRaisesRegex(ValueError, message): reader.read_gguf(GuardedPath())

    def test_source_pin_rejected_before_dependency_or_parse(self):
        p = self.root/'model.safetensors'; p.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Source integrity'):
            writer.check_sources(self.root, {'versions': {}, 'files': {'model.safetensors': {'bytes': 7, 'sha256': '0'*64}}})

    def test_secondary_gate_rejects_out_of_bound_and_nan(self):
        # A forged advisory boolean must not bypass recomputing the actual metrics.
        good = dict(name='diagnostic', vector_max_abs=0.0, vector_cosine=1.0,
                    final_hidden_max_abs=0.0, within_frozen_gates=True)
        oracle.enforce_secondary_gates([good])
        for metric, value in [('vector_max_abs', 1e-3), ('vector_cosine', .99),
                              ('final_hidden_max_abs', .01), ('vector_max_abs', float('nan'))]:
            with self.subTest(metric=metric, value=value):
                row = dict(good); row[metric] = value
                with self.assertRaisesRegex(ValueError, 'failed frozen gates: diagnostic'):
                    oracle.enforce_secondary_gates([row])


if __name__ == '__main__': unittest.main()
