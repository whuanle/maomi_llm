"""Container validity must stay separate from executable architecture support."""
from copy import deepcopy
from pathlib import Path
import unittest

from translation import validate_source_probe


class TranslationCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.sha = "a" * 64
        self.probe = {"modelSha256": self.sha, "loadAttempted": True, "loadSupported": False,
                      "controlledAfterUnloadBytes": 0, "inferenceMs": None, "fileFormat": "Safetensors",
                      "containerStatus": "Valid", "architecture": "hunyuan_v1_dense", "loadError": "UnsupportedArchitecture", "compute": "NotEvaluated"}

    def test_valid_hunyuan_container_is_not_an_invalid_format(self):
        validate_source_probe(Path("model.safetensors"), self.sha, self.probe)
        old_classification = {**self.probe, "containerStatus": "Invalid", "loadError": "InvalidFormat"}
        with self.assertRaises(ValueError):
            validate_source_probe(Path("model.safetensors"), self.sha, old_classification)

    def test_pytorch_stays_a_container_rejection(self):
        probe = {**self.probe, "fileFormat": None, "containerStatus": "Invalid", "architecture": None, "loadError": "InvalidFormat"}
        validate_source_probe(Path("pytorch_model.bin"), self.sha, probe)

    def test_missing_load_or_failed_lifetime_or_fabricated_inference_fails(self):
        for key, value in [("modelSha256", "b" * 64), ("loadAttempted", False), ("loadSupported", True),
                           ("controlledAfterUnloadBytes", 1), ("inferenceMs", 1.0), ("loadError", "IoError")]:
            changed = deepcopy(self.probe)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_source_probe(Path("model.safetensors"), self.sha, changed)


if __name__ == "__main__":
    unittest.main()
