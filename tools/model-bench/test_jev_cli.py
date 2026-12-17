"""JEV compatibility CLI: real load, honest rejections and resource cleanup."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BEN = ROOT / "benchmarks/Maomi.LLM.Jev.Benchmarks/bin/Release/net11.0/Maomi.LLM.Jev.Benchmarks.dll"
REFERENCE = ROOT / "tests/fixtures/jev/maomi-jev-reference.gguf"


@unittest.skipUnless(BEN.exists(), "Build Maomi.LLM.Benchmarks first")
class JevCliTests(unittest.TestCase):
    def probe(self, root, model, expected="supported", extra=()):
        output = root / "result.json"
        output.unlink(missing_ok=True)
        result = subprocess.run(["dotnet", str(BEN), "--jev-compatibility", str(model),
                                 "--json", str(output), "--expect", expected, *extra],
                                capture_output=True, text=True, timeout=30)
        return result, json.loads(output.read_text("utf-8")) if output.exists() else None

    def test_reference_executes_and_releases_all_reservations(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, report = self.probe(Path(temporary), REFERENCE)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(report["loaded"] and report["passed"] and report["sessionChecksPassed"])
            self.assertEqual(report["architecture"], "maomijev")
            for field in ("loadMs", "firstInferenceUs", "warmP50Us", "warmP95Us", "warmP99Us"):
                self.assertGreaterEqual(report[field], 0)
            self.assertLessEqual(report["warmP50Us"], report["warmP95Us"])
            self.assertLessEqual(report["warmP95Us"], report["warmP99Us"])
            self.assertEqual(report["reservedAfterInspect"], 0)
            self.assertEqual(report["reservedAfterDispose"], 0)
            self.assertEqual(report["activeSessionsAfterDispose"], 0)
            self.assertEqual(report["activeComputeAfterDispose"], 0)
            self.assertEqual(report["queuedAfterDispose"], 0)

    def test_foreign_valid_architecture_is_not_a_successful_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "foreign.gguf"
            model.write_bytes(REFERENCE.read_bytes().replace(b"maomijev", b"otherjev"))
            result, report = self.probe(root, model, "rejected")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(report["loadErrorCode"], "UnsupportedArchitecture")
            self.assertEqual(report["format"], "Valid")
            self.assertFalse(report["loaded"])
            self.assertTrue(report["passed"])
            for field in ("loadMs", "firstInferenceUs", "warmP50Us", "measuredManagedAllocatedBytes"):
                self.assertIsNone(report[field])
            self.assertEqual(report["reservedAfterDispose"], 0)
            result, report = self.probe(root, model)
            self.assertEqual(result.returncode, 3)
            self.assertFalse(report["passed"])

    def test_missing_and_corrupt_are_never_expected_architecture_passes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, report = self.probe(root, root / "missing.gguf", "rejected")
            self.assertEqual(result.returncode, 2)
            self.assertIsNone(report)
            model = root / "truncated.gguf"
            model.write_bytes(REFERENCE.read_bytes()[:1000])
            result, report = self.probe(root, model, "rejected")
            self.assertEqual(result.returncode, 3)
            self.assertFalse(report["passed"])
            self.assertFalse(report["loaded"])
            self.assertIsNone(report["firstInferenceUs"])
            self.assertEqual(report["reservedAfterDispose"], 0)

    def test_invalid_options_and_expectation_mismatch_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for extra in (("--metadata-mb", "0"), ("--metadata-mb", "513"),
                          ("--metadata-mb", "x"), ("--unknown", "true"), ("--expect", "supported")):
                result, report = self.probe(root, REFERENCE, extra=extra)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIsNone(report)
            result, report = self.probe(root, REFERENCE, "rejected")
            self.assertEqual(result.returncode, 3)
            self.assertTrue(report["loaded"])
            self.assertFalse(report["passed"])


if __name__ == "__main__":
    unittest.main()
