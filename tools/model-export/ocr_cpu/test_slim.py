import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import edge_cpu
import prune_ovis
from run_cpu import text_fields

try:
    import torch
except ImportError:
    torch = None


class SlimTests(unittest.TestCase):
    def test_only_empty_slim_prefix_is_removed(self):
        raw = "<think>\n\n</think>\n\n甲"
        self.assertEqual(
            text_fields(raw, "ovisocr3-slim"), {"text": "甲", "raw_text": raw}
        )
        self.assertEqual(text_fields(raw, "ovisocr3-balanced"), {"text": raw})
        for text in (
            "甲" + raw,
            "<think>甲</think>\n乙",
            "<think></think>\n",
            "<think></think>甲",
        ):
            self.assertEqual(text_fields(text, "ovisocr3-slim"), {"text": text})

    def test_vocabulary_closure(self):
        tokens = ["a", "b", "c", "d", "abc", "ab", "cd", "<image>"]
        ids, merges = prune_ovis.select(
            tokens, [1] * 7 + [3], ["a b", "ab c", "c d"], english=5, chinese=0
        )
        self.assertEqual(ids, [0, 1, 2, 3, 4, 5, 7])
        self.assertEqual(merges, ["a b", "ab c"])

    @unittest.skipIf(torch is None, "CPU torch optional for inference")
    def test_distillation_reduces_training_error(self):
        x = torch.tensor(
            [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [1.0, 1.0, 1.0], [2.0, 1.0, 1.5]]
        )
        w = torch.tensor([[2.0, 3.0, 1.0], [-2.0, 1.0, 1.0]])
        idx, raw, _ = prune_ovis.fit(x, w, 2, 0.25, refit=False)
        indices, new, ratio = prune_ovis.fit(x, w, 2, 0.25)
        self.assertEqual(idx.tolist(), indices.tolist())

        def mse(weight):
            return (
                (x[:, idx] @ torch.from_numpy(weight).T - x @ w.T)
                .square()
                .mean()
                .item()
            )

        self.assertLess(mse(new), mse(raw))
        self.assertAlmostEqual(ratio, mse(new) / mse(raw), places=5)
        with self.assertRaises(ValueError):
            prune_ovis.fit(x * float("nan"), w, 2, 0.25)

    def test_slim_page_routing(self):
        from contextlib import nullcontext

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("slim", "balanced"):
                folder = root / name
                folder.mkdir()
                (folder / "manifest.json").write_text(
                    json.dumps(
                        dict(base="ATH-MaaS/OvisOCR3", profile="ovisocr3-" + name)
                    )
                )
            images = []
            for i, size in enumerate([(200, 130), (650, 900)]):
                path = root / f"{i}.png"
                Image.new("RGB", size, "white").save(path)
                images.append(path)
            args = SimpleNamespace(
                task="auto",
                images=images,
                vision=root / "slim",
                page_vision=None,
                server="stub",
                threads=2,
            )

            def pair(folder):
                return folder / "model.gguf", folder / "vision.gguf", "prompt"

            with patch("edge_cpu.load_pair", side_effect=pair), patch(
                "edge_cpu.server", side_effect=lambda *args: nullcontext((None, None))
            ) as server, patch("edge_cpu.recognize", return_value=("text", "stop", 1)):
                with self.assertRaisesRegex(ValueError, "page-vision"):
                    edge_cpu.run(args, root)
                args.page_vision = root / "balanced"
                rows = edge_cpu.run(args, root)
                self.assertEqual([r["route"] for r in rows], ["region", "page"])
                self.assertEqual(
                    [a.args[0].model.parent.name for a in server.call_args_list[-2:]],
                    ["slim", "balanced"],
                )
