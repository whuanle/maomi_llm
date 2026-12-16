import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


import evaluate
import edge_cpu
import quantize
import run_cpu
from PIL import Image, ImageDraw


class ExportTests(unittest.TestCase):
    def test_edge_is_model_specific(self):
        with self.assertRaisesRegex(ValueError, "OvisOCR3"):
            quantize.convert(
                "X", {}, None, None, "tool", 2, "Q4_K_M", "Q8_0", edge="compact"
            )

    def test_edge_routes(self):
        image = Image.new("RGB", (250, 60), "white")
        draw = ImageDraw.Draw(image)
        draw.text((10, 6), "Amount 19.95", fill="black")
        self.assertEqual(edge_cpu.choose(image, "auto"), "line")
        draw.text((10, 35), "Total 39.90", fill="black")
        self.assertEqual(edge_cpu.choose(image, "auto"), "region")
        self.assertEqual(edge_cpu.choose(image, "page"), "page")
        self.assertEqual(edge_cpu.choose(image.resize((880, 480)), "auto"), "page")
        with self.assertRaises(ValueError):
            edge_cpu.choose(image.resize((800, 40)), "line")

    def test_edge_stays_local_for_short_lines(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            image = Image.new("RGB", (250, 60), "white")
            ImageDraw.Draw(image).text((10, 8), "Short", fill="black")
            image.save(p / "in.png")
            args = SimpleNamespace(
                images=[p / "in.png"],
                task="auto",
                line_dll="dll",
                line_model="tiny",
                min_confidence=0.85,
            )
            with patch(
                "edge_cpu.subprocess.run",
                return_value=SimpleNamespace(
                    returncode=0, stdout=b'{"text":"Short","confidence":0.96}'
                ),
            ) as worker, patch("edge_cpu.load_pair") as load:
                self.assertEqual(edge_cpu.run(args, p)[0]["route"], "line")
                load.assert_not_called()
                worker.return_value.stdout = b'{"text":"","confidence":0.0}'
                args.vision = None
                with self.assertRaisesRegex(ValueError, "--vision"):
                    edge_cpu.run(args, p)

    def test_inventory(self):
        for spec in quantize.CATALOG.values():
            self.assertEqual(len(spec["files"]), 2)
            self.assertEqual(sum("mmproj" in k for k in spec["files"]), 1)
            for digest in spec["files"].values():
                self.assertRegex(digest, "^[0-9a-f]{64}$")

    def test_before_quantization(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "text.gguf"
            src.write_bytes(b"bad")
            with patch("quantize.subprocess.run") as call:
                with self.assertRaisesRegex(ValueError, "checksum"):
                    quantize.convert(
                        "X",
                        dict(files={"text.gguf": "123", "mmproj.gguf": "123"}),
                        root,
                        root / "out",
                        "test",
                        4,
                        "Q4_K_M",
                        "Q8_0",
                    )
                call.assert_not_called()
                self.assertFalse((root / "out").exists())

    def test_failed_second_component(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            files = {}
            for name in ("text.gguf", "mmproj.gguf"):
                (root / name).write_bytes(b"source")
                files[name] = quantize.sha256(root / name)
            with patch(
                "quantize.subprocess.run",
                side_effect=[
                    quantize.subprocess.CompletedProcess([], 0, b""),
                    quantize.subprocess.CompletedProcess([], 1, b"error"),
                ],
            ), patch("quantize.check_pair", return_value={"bytes": 1, "types": {}}):
                with self.assertRaisesRegex(RuntimeError, "error"):
                    quantize.convert(
                        "X",
                        dict(files=files),
                        root,
                        root / "out",
                        "test",
                        4,
                        "Q4_K_M",
                        "Q8_0",
                    )
            self.assertEqual({p.name for p in root.iterdir()}, set(files))

    def test_reject_renamed_or_reshaped_tensor(self):
        meta = dict(architecture="clip", types={"Q8_0": 1})
        with patch(
            "quantize.inspect_model",
            side_effect=[(meta, {"abc": (32, 32)}), (meta, {"abc": (16, 64)})],
        ):
            with self.assertRaisesRegex(ValueError, "shapes"):
                quantize.check_pair(Path("original"), Path("out"))

    def test_existing_output_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(FileExistsError):
                quantize.convert("X", {}, root, root, "test", 4, "Q4_K_M", "Q8_0")

    def test_regions(self):
        rows = json.loads(Path(__file__).with_name("regions.json").read_text())
        self.assertEqual(len({r["page"] for r in rows}), 15)
        for r in rows:
            self.assertRegex(r["sha256"], "^[0-9a-f]{64}$")

    def test_verify_before_inference(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = {"prompt": "OCR:", "artifacts": {}}
            for role in ("vision", "language"):
                path = root / f"{role}.gguf"
                path.write_bytes(b"GGUF")
                data["artifacts"][role] = dict(
                    file=path.name, bytes=4, sha256=quantize.sha256(path)
                )
            (root / "manifest.json").write_text(json.dumps(data))
            self.assertEqual(
                run_cpu.load_pair(root),
                (root / "language.gguf", root / "vision.gguf", "OCR:"),
            )
            (root / "vision.gguf").write_bytes(b"1234")
            with self.assertRaisesRegex(ValueError, "checksum"):
                run_cpu.load_pair(root)

    def test_cer(self):
        self.assertEqual(evaluate.normalize(" 中  \nA "), "中A")
        self.assertEqual(evaluate.distance("重要", "重大"), 1)
        self.assertEqual(evaluate.distance("", "abc"), 3)
        self.assertEqual(evaluate.distance("kitten", "sitting"), 3)


if __name__ == "__main__":
    unittest.main()
