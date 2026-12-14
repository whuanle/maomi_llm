"""Regression checks for offline snapshot isolation and failed publication cleanup."""
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from common import ASSETS, LOCK, PROFILES, REF, checked_source, fix_cpu, load_model, select_languages, tokenizer_pair, write_bytes
from export import raw_bytes, write_verified
import torch


class QualificationChecks(unittest.TestCase):
    def test_only_locked_sources_reach_real_hf_loaders(self):
        entries = json.loads(LOCK.read_bytes())["models"]
        for profile in PROFILES:
            with self.subTest(profile=profile), tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root:
                directory = Path(root) / profile
                directory.mkdir()
                entry = next(model for model in entries if model["id"] == profile)
                names = {file["file"] for file in entry["files"]}
                for name in names:
                    shutil.copyfile(ASSETS / profile / name, directory / name)
                extra = {"added_tokens.json": b'{"UNLOCKED_TOKENIZER_MARKER":128104}'}
                if profile == "small100":
                    extra["generation_config.json"] = b'{"no_repeat_ngram_size":137}'
                else:
                    extra["model.safetensors"] = b"unlocked alternate weight file"
                for name, content in extra.items():
                    (directory / name).write_bytes(content)

                with checked_source(profile, assets=Path(root)) as (snapshot, model_lock):
                    self.assertEqual(names, {p.name for p in snapshot.iterdir()})
                    self.assertTrue(all(not os.path.samefile(directory / n, snapshot / n) for n in names))
                    tokenizer, _ = tokenizer_pair(profile, snapshot)
                    select_languages(tokenizer, profile, "en", "zh")
                    fixture = json.loads((REF / profile / "fixture.json").read_bytes())
                    self.assertEqual(fixture["input_ids"], tokenizer("Hello, world!")["input_ids"])
                    self.assertNotIn("UNLOCKED_TOKENIZER_MARKER", tokenizer.get_added_vocab())
                    model = load_model(snapshot)
                    self.assertEqual(0, model.generation_config.no_repeat_ngram_size)
                    manifest = json.loads((REF / profile / "export-manifest.json").read_bytes())
                    shared = model.model.shared.weight
                    self.assertEqual(manifest["tensors"]["model.shared.weight"]["sha256"],
                                     hashlib.sha256(raw_bytes(shared)).hexdigest())
                    self.assertEqual(profile, model_lock["id"])
                    del shared, model, tokenizer
                    gc.collect()
                self.assertFalse(snapshot.exists())
                self.assertTrue(all((directory / name).read_bytes() == content for name, content in extra.items()))
                (directory / "config.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "Source mismatch"):
                    with checked_source(profile, assets=Path(root)):
                        self.fail("An altered locked file reached the consumer")

    def test_write_and_close_errors_leave_no_staged_or_published_file(self):
        original_open = Path.open
        for writer in ("bytes", "safetensors"):
            for stage in ("write", "close"):
                with self.subTest(writer=writer, stage=stage), tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root:
                    dest = Path(root) / "output"

                    @contextmanager
                    def failed_open(path, mode, *args, **kwargs):
                        with original_open(path, mode, *args, **kwargs) as stream:
                            if mode == "xb" and stage == "write":
                                original_write = stream.write
                                def partial_write(data):
                                    original_write(data[:1])
                                    raise OSError("injected write failure")
                                with patch.object(stream, "write", partial_write):
                                    yield stream
                            else:
                                yield stream
                        if mode == "xb" and stage == "close":
                            raise OSError("injected close failure")

                    with patch.object(Path, "open", failed_open), self.assertRaisesRegex(OSError, "injected"):
                        if writer == "bytes":
                            write_bytes(dest, b"payload")
                        else:
                            write_verified(dest, {"weight": torch.zeros(2, dtype=torch.float32)})
                    self.assertEqual([], list(Path(root).iterdir()))


if __name__ == "__main__":
    fix_cpu()
    unittest.main(verbosity=2)
