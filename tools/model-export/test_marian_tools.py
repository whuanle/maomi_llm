"""Fail-closed tool boundaries must survive Python optimization."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path(os.environ.get("MAOMI_TRANSLATION_PYTHON", ROOT / "artifacts/model-research/translation/venv/Scripts/python.exe"))
MODELS = Path(os.environ.get("MAOMI_MODELS", "G:/models/maomi-bench"))


class MarianToolIntegrityTests(unittest.TestCase):
    def test_optimized_scoring_rejects_wrong_prediction_identity(self):
        with tempfile.TemporaryDirectory(prefix="marian-score-", dir=ROOT / "artifacts/translation") as folder:
            temporary = Path(folder); prediction = temporary / "prediction.json"; output = temporary / "score.json"
            prediction.write_text(json.dumps({"modelSha256": "0" * 64}), encoding="utf-8")
            process = subprocess.run([str(PYTHON), "-O", "tools/model-eval/score_translation.py", "--references", "artifacts/model-research/translation", "--predictions", str(prediction), "--output", str(output)], cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("Unknown model SHA256", process.stderr)
            self.assertFalse(output.exists())
    def test_all_corrupt_source_guards_survive_optimized_python(self):
        with tempfile.TemporaryDirectory(prefix="marian-guard-", dir=ROOT / "artifacts/translation") as folder:
            temporary = Path(folder)
            (temporary / "pytorch_model.bin").write_bytes(b"invalid checkpoint")
            (temporary / "source.spm").write_bytes(b"invalid spm")
            output = temporary / "output"
            commands = [
                ["tools/model-export/export_marian_f32.py", "--model-dir", str(temporary), "--research-dir", str(temporary), "--canonical-f16", str(temporary / "missing.gguf"), "--output", str(output), "--manifest", str(temporary / "manifest")],
                ["tools/model-export/verify_marian_gguf.py", "--model-dir", str(temporary), "--canonical-f16", str(temporary / "missing.gguf"), "--gguf", str(temporary / "missing-f32.gguf")],
                ["tools/model-eval/generate_marian_tokenizer_goldens.py", "--model-dir", str(temporary), "--research-dir", str(temporary), "--output", str(output)],
                ["tools/model-eval/translation_numeric_reference.py", "--source", str(temporary), "--output", str(output)],
            ]
            for command in commands:
                process = subprocess.run([str(PYTHON), "-O", *command], cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(process.returncode, 0, command)
                self.assertIn("hash mismatch", process.stderr.lower(), process.stderr)
                self.assertFalse(output.exists())

    def test_export_is_reproducible_at_another_output_root(self):
        with tempfile.TemporaryDirectory(prefix="marian-repeat-", dir=ROOT / "artifacts/translation") as folder:
            temporary = Path(folder)
            output = temporary / "new-f32.gguf"
            process = subprocess.run([str(PYTHON), "-O", "tools/model-export/export_marian_f32.py", "--model-dir", str(MODELS / "opus-mt-en-zh"),
                                      "--research-dir", "artifacts/model-research/translation", "--canonical-f16", str(MODELS / "opus-mt-en-zh/gguf/maomi-marian-en-zh-f16.gguf"),
                                      "--output", str(output), "--manifest", str(temporary / "manifest.json"), "--gguf-module-dir", "artifacts/fixture-tools/venv/Lib/site-packages"],
                                     cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertEqual(process.returncode, 0, process.stderr)
            with output.open("rb") as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), "a699f3469067079dc1fe20f6431bd7853ef3a2feb9ecf9bcab5179f8a1be5e63")


if __name__ == "__main__":
    unittest.main()
