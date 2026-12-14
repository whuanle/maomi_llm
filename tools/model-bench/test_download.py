import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from download import parallel_remainder, verify, fetch


class Response(io.BytesIO):
    status = 206

    def __init__(self, data, start, end, total):
        super().__init__(data)
        self.headers = {"Content-Range": f"bytes {start}-{end - 1}/{total}"}


class DownloadTests(unittest.TestCase):
    def test_parallel_ranges_preserve_prefix_and_assemble_in_byte_order(self):
        raw = bytes(range(256)) * 40000
        entry = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "url": "https://test.invalid/weights"}

        def response(request, **kwargs):
            first, last = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
            return Response(raw[first:last + 1], first, last + 1, len(raw))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.partial"
            path.write_bytes(raw[:317])
            with patch("urllib.request.urlopen", response):
                parallel_remainder(path, entry, lanes=3)
            self.assertEqual(verify(path, entry), entry["sha256"])
            self.assertEqual(path.read_bytes(), raw)

    def test_bad_existing_final_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "test"
            folder.mkdir()
            path = folder / "model.bin"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "preserved"):
                fetch({"id": "test"}, {"file": "model.bin", "bytes": 3, "sha256": hashlib.sha256(b"new").hexdigest()}, directory)
            self.assertEqual(path.read_bytes(), b"bad")

    def test_upstream_hash_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            path.write_bytes(b"abc")
            with self.assertRaisesRegex(ValueError, "no integrity hash"):
                verify(path, {"bytes": 3})


if __name__ == "__main__":
    unittest.main()
