"""Integration regression: foreign/missing assets never become inference wins."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BEN = ROOT / "benchmarks/Maomi.LLM.Benchmarks/bin/Release/net11.0/Maomi.LLM.Benchmarks.dll"


@unittest.skipUnless(BEN.exists(), "Build Maomi.LLM.Benchmarks first")
class CatalogCliTests(unittest.TestCase):
    def test_verified_supported_foreign_and_missing_have_distinct_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = (ROOT / "tests/fixtures/jev/maomi-jev-reference.gguf").read_bytes()
            models = []
            for name, fmt, content in [("jev", "gguf", raw), ("foreign", "safetensors", b"foreign-format"), ("missing", "gguf", b"absent")]:
                folder = root / name
                folder.mkdir()
                file = "model.gguf" if fmt == "gguf" else "model.safetensors"
                if name != "missing":
                    (folder / file).write_bytes(content)
                models.append({"id": name, "task": "event" if name == "jev" else "decision", "format": fmt,
                               "repo": "test/local", "revision": "test", "files": [{"file": file, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}]})
            catalog = root / "lock.json"
            catalog.write_text(json.dumps({"root": str(root), "models": models}), "utf-8")
            output = root / "report.json"
            result = subprocess.run(["dotnet", str(BEN), "--catalog", str(catalog), "--json", str(output)], capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 1, result.stderr.decode(errors="replace"))
            supported, foreign, missing = json.loads(output.read_text("utf-8"))["results"]
            self.assertEqual(supported["compute"], "Supported")
            self.assertIsNotNone(supported["loadMs"])
            self.assertIsNotNone(supported["firstInferenceUs"])
            self.assertEqual(foreign["assetStatus"], "verified")
            self.assertEqual(foreign["compute"], "Unsupported")
            self.assertIsNone(foreign["loadMs"])
            self.assertIsNone(foreign["qualityScore"])
            self.assertEqual(missing["assetStatus"], "incomplete-or-invalid")
            self.assertEqual(missing["compute"], "NotEvaluated")
            self.assertIsNone(missing["firstInferenceUs"])
            # A CI support gate must fail even when every file is intact.
            catalog.write_text(json.dumps({"root": str(root), "models": models[:2]}), "utf-8")
            strict = subprocess.run(["dotnet", str(BEN), "--catalog", str(catalog), "--json", str(output), "--require-executable", "true"], capture_output=True, timeout=30)
            self.assertEqual(strict.returncode, 3)
            report = json.loads(output.read_text("utf-8"))
            self.assertFalse(report["allModelsExecutable"])
            self.assertEqual(report["verifiedComponentCount"], 2)
            self.assertEqual(report["executableComponentCount"], 1)

    def test_corrupt_hash_is_not_benchmarked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "bad").mkdir()
            (root / "bad/model.gguf").write_bytes(b"tampered")
            catalog = root / "lock.json"
            catalog.write_text(json.dumps({"root": str(root), "models": [{"id": "bad", "task": "event", "format": "gguf", "repo": "test/local", "revision": "test", "files": [{"file": "model.gguf", "bytes": 8, "sha256": "0" * 64}]}]}), "utf-8")
            output = root / "report.json"
            result = subprocess.run(["dotnet", str(BEN), "--catalog", str(catalog), "--json", str(output)], capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 1)
            row = json.loads(output.read_text("utf-8"))["results"][0]
            self.assertIn("SHA-256 mismatch", row["assetIssues"][0])
            self.assertIsNone(row["loadMs"])


if __name__ == "__main__":
    unittest.main()
