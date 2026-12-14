"""Independent wire-format oracle; production writer is never used to parse output."""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import export_jev_gguf as exporter

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tests/fixtures/jev/ebpf_jev_model.bin"
SHA = "AFA761AC56556F1B3D185417198861FA2DF32CFA1D92EC7594D31B9662440313"
SPECS = [
    ("jev.emb", 24, [16, 1024], 16, 16384),
    ("jev.w1", 24, [64, 64], 16400, 4096),
    ("jev.b1", 26, [64], 20496, 256),
    ("jev.w2", 24, [64, 4], 20752, 256),
    ("jev.b2", 26, [4], 21008, 16),
    ("jev.sigmoid_lut", 26, [256], 21024, 256),
]


def decode(blob):
    """Minimal independent GGUF v3 STRING/UINT32 reader for this fixed fixture."""
    stream = io.BytesIO(blob)
    def integer(fmt):
        return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]
    def text():
        return stream.read(integer("Q")).decode("utf-8")
    assert stream.read(4) == b"GGUF"
    assert integer("I") == 3
    count, keys = integer("Q"), integer("Q")
    metadata = []
    for _ in range(keys):
        name, kind = text(), integer("I")
        assert kind in (4, 8)
        metadata.append((name, kind, text() if kind == 8 else integer("I")))
    tensors = []
    for _ in range(count):
        name, ndim = text(), integer("I")
        dims = [integer("Q") for _ in range(ndim)]
        kind, offset = integer("I"), integer("Q")
        tensors.append((name, kind, dims, offset))
    directory_end = stream.tell()
    start = (directory_end + 31) // 32 * 32
    return metadata, tensors, start, directory_end


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.input = self.directory / "input.bin"
        self.raw = SOURCE.read_bytes()
        self.input.write_bytes(self.raw)
        self.output = self.directory / "out.gguf"
        self.manifest = self.directory / "manifest.json"

    def export(self):
        exporter.export_reference(self.input, self.output, self.manifest)

    def invalid(self, raw, message):
        self.input.write_bytes(raw)
        self.output.write_bytes(b"existing gguf")
        self.manifest.write_bytes(b"existing manifest")
        with self.assertRaisesRegex(ValueError, message):
            self.export()
        self.assertEqual(self.output.read_bytes(), b"existing gguf")
        self.assertEqual(self.manifest.read_bytes(), b"existing manifest")
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()),
                         ["input.bin", "manifest.json", "out.gguf"])

    def test_source_length_minus_and_plus_one(self):
        for raw in (self.raw[:-1], self.raw + b"\0"):
            with self.subTest(length=len(raw)):
                self.invalid(raw, "21,280")

    def test_huge_input_has_one_bounded_read(self):
        class Huge(io.BytesIO):
            def read(inner, size=-1):
                self.assertEqual(size, 21281)
                return super().read(size)
        huge = Huge(self.raw + b"x" * 100000)
        with patch("pathlib.Path.open", return_value=huge):
            with self.assertRaisesRegex(ValueError, "21,280"):
                exporter.read_reference(self.input)
        # A real path with logical length 2 GiB also fails without reading it all.
        with self.input.open("r+b") as file:
            file.truncate(2 * 1024**3)
        with self.assertRaisesRegex(ValueError, "21,280"):
            self.export()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.manifest.exists())

    def test_bad_magic_including_ascii_jev1(self):
        self.invalid(b"JEV1" + self.raw[4:], "magic")

    def test_invalid_shifts(self):
        for offset in (8, 9, 12):
            for value in (31, 255):
                with self.subTest(offset=offset, value=value):
                    raw = bytearray(self.raw)
                    raw[offset] = value
                    self.invalid(raw, "shift")

    def test_sha_rejects_otherwise_valid_model(self):
        raw = bytearray(self.raw)
        raw[16] ^= 1
        self.invalid(raw, "SHA-256")

    def test_all_tensor_bytes_and_lut_i32(self):
        self.export()
        blob = self.output.read_bytes()
        _, tensors, start, end = decode(blob)
        self.assertEqual(blob[end:start], bytes(start - end))
        self.assertEqual(len(tensors), 6)
        previous = 0
        total = 0
        for tensor, spec in zip(tensors, SPECS):
            name, kind, dims, offset = tensor
            expected_name, expected_kind, expected_dims, source, length = spec
            self.assertEqual((name, kind, dims), (expected_name, expected_kind, expected_dims))
            self.assertEqual(offset, (previous + 31) // 32 * 32)
            self.assertEqual(blob[start + previous:start + offset], bytes(offset - previous))
            expected = self.raw[source:source + length]
            if name.endswith("sigmoid_lut"):
                expected = b"".join(struct.pack("<i", value) for value in expected)
                self.assertEqual(list(struct.unpack("<256i", blob[start + offset:start + offset + 1024])),
                                 list(self.raw[21024:21280]))
            self.assertEqual(blob[start + offset:start + offset + len(expected)], expected)
            previous = offset + len(expected)
            total += len(expected)
        self.assertEqual(total, 22032)
        self.assertEqual(len(blob), start + previous)

    def test_metadata_exact_types_values_order_and_determinism(self):
        self.export()
        first, first_manifest = self.output.read_bytes(), self.manifest.read_bytes()
        self.export()
        self.assertEqual(first, self.output.read_bytes())
        self.assertEqual(first_manifest, self.manifest.read_bytes())
        metadata, _, _, _ = decode(first)
        self.assertEqual(metadata, [
            ("general.architecture", 8, "maomijev"),
            ("general.name", 8, "maomi-jev-reference"),
            ("general.alignment", 4, 32),
            ("maomi.profile", 8, "jev.int8-recurrent.v1"),
            ("maomi.schema_version", 4, 1),
            ("maomi.reference_revision", 8, "llm.asm:31ec3af03ce17c3179488357e24adcf0b3db738e"),
            ("maomi.jev.model_gen", 4, struct.unpack_from("<I", self.raw, 4)[0]),
            ("maomi.jev.shift1", 4, self.raw[8]), ("maomi.jev.shift2", 4, self.raw[9]),
            ("maomi.jev.emb_shift", 4, self.raw[12]), ("maomi.jev.thresh_deny", 4, self.raw[10]),
            ("maomi.jev.max_uncertainty", 4, self.raw[11]),
        ])
        # Relocating the input/outputs cannot change GGUF bytes or its digest.
        other = self.directory / "other.gguf"
        exporter.export_reference(SOURCE, other, self.directory / "other.json")
        self.assertEqual(first, other.read_bytes())

    def test_manifest_frozen_provenance_and_ranges(self):
        self.export()
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest["input"]["sha256"], SHA)
        self.assertEqual(manifest["input"]["bytes"], 21280)
        self.assertEqual(manifest["output"]["bytes"], self.output.stat().st_size)
        self.assertEqual(manifest["output"]["sha256"], hashlib.sha256(self.output.read_bytes()).hexdigest().upper())
        self.assertEqual(manifest["source"]["commit"], "31ec3af03ce17c3179488357e24adcf0b3db738e")
        self.assertEqual(manifest["source"]["path"], "05-ebpf-jev/ml/out/ebpf_jev_model.bin")
        self.assertEqual(manifest["source"]["reserved_bytes"], list(self.raw[13:16]))
        self.assertEqual(manifest["ggml_spec_commit"], "4b326040f9303c302abf1ab9703261be2286b167")
        self.assertEqual(manifest["profile"], "jev.int8-recurrent.v1")
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["weight_bytes"], 22032)
        _, tensors, start, _ = decode(self.output.read_bytes())
        for recorded, tensor, spec in zip(manifest["tensors"], tensors, SPECS):
            name, kind, dims, offset = tensor
            self.assertEqual(recorded["name"], name)
            self.assertEqual(recorded["type_id"], kind)
            self.assertEqual(recorded["dimensions"], dims)
            self.assertEqual(recorded["relative_offset"], offset)
            self.assertEqual(recorded["absolute_offset"], start + offset)
            self.assertEqual(recorded["source_range"], {"offset": spec[3], "bytes": spec[4]})
            self.assertEqual(recorded["bytes"], 1024 if name.endswith("lut") else spec[4])
        self.assertTrue(manifest["licenses"])

    def test_path_collisions_resolved_and_hardlinked(self):
        aliases = [self.input, self.directory / "sub/../input.bin"]
        (self.directory / "sub").mkdir()
        alias = self.directory / "hard.bin"
        os.link(self.input, alias)
        aliases.append(alias)
        for target in aliases:
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "distinct"):
                    exporter.export_reference(self.input, target, self.manifest)
                with self.assertRaisesRegex(ValueError, "distinct"):
                    exporter.export_reference(self.input, self.output, target)
        with self.assertRaisesRegex(ValueError, "distinct"):
            exporter.export_reference(self.input, self.output, self.output)
        self.assertEqual(self.input.read_bytes(), self.raw)

    def test_staging_failure_preserves_existing_and_cleans_own_temp(self):
        self.output.write_bytes(b"old")
        self.manifest.write_bytes(b"old manifest")
        original = exporter.stage_file
        calls = []
        def fail_second(path, contents):
            calls.append(path)
            if len(calls) == 2:
                raise OSError("stage failure")
            return original(path, contents)
        with patch.object(exporter, "stage_file", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "stage failure"):
                self.export()
        self.assertEqual(self.output.read_bytes(), b"old")
        self.assertEqual(self.manifest.read_bytes(), b"old manifest")
        self.assertEqual(len(list(self.directory.iterdir())), 3)

    def test_stage_write_failure_cleans_its_temp(self):
        with patch.object(exporter.os, "fsync", side_effect=OSError("flush failed")):
            with self.assertRaisesRegex(OSError, "flush failed"):
                self.export()
        self.assertEqual([p.name for p in self.directory.iterdir()], ["input.bin"])

    def test_first_replace_failure_preserves_targets_and_cleans_temps(self):
        self.output.write_bytes(b"old")
        self.manifest.write_bytes(b"old manifest")
        with patch.object(exporter.os, "replace", side_effect=OSError("locked")):
            with self.assertRaisesRegex(OSError, "locked"):
                self.export()
        self.assertEqual(self.output.read_bytes(), b"old")
        self.assertEqual(self.manifest.read_bytes(), b"old manifest")
        self.assertEqual(len(list(self.directory.iterdir())), 3)

    def test_replace_failure_reports_partial_publication_without_deleting_targets(self):
        self.output.write_bytes(b"old")
        self.manifest.write_bytes(b"old manifest")
        original = os.replace
        count = 0
        def fail_second(source, destination):
            nonlocal count
            count += 1
            if count == 2:
                raise OSError("manifest locked")
            original(source, destination)
        with patch.object(exporter.os, "replace", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "GGUF published.*manifest.*not published"):
                self.export()
        self.assertEqual(self.output.read_bytes()[:4], b"GGUF")
        self.assertEqual(self.manifest.read_bytes(), b"old manifest")
        self.assertEqual(len(list(self.directory.iterdir())), 3)


if __name__ == "__main__":
    unittest.main()
