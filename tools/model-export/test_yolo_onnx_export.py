"""Tests for the local YOLO .pt to ONNX export tool."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_yolo_onnx as exporter


class FakeModel:
    def __init__(self, names, task, end2end=False):
        self.names = names
        self.task = task
        self.end2end = end2end

    def export(self, **kwargs):
        raise AssertionError("Fake export was not configured.")


class YoloExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.input = self.directory / "yolo11n.pt"
        self.input.write_bytes(b"fake local checkpoint")

    @staticmethod
    def inspect_graph(shape=None, data_type="FLOAT", output_shape=None,
                      output_data_type="FLOAT", opsets=None):
        return {
            "inputs": [{
                "name": "images",
                "shape": [1, 3, 640, 640] if shape is None else shape,
                "elem_type": 1 if data_type == "FLOAT" else 10,
                "data_type": data_type,
            }],
            "outputs": [{
                "name": "output0",
                "shape": [1, 6, 8400] if output_shape is None else output_shape,
                "elem_type": 1 if output_data_type == "FLOAT" else 10,
                "data_type": output_data_type,
            }],
            "opsets": [{"domain": "", "version": 17}] if opsets is None else opsets,
        }

    def fake_ultralytics(self, *, names=None, task="detect", end2end=False,
                         export_error=None):
        export_calls = []

        def yolo_loader(path):
            model = FakeModel({0: "person", 1: "car"} if names is None else names,
                              task, end2end)
            model.temp_input = Path(path).with_suffix(".onnx")

            def export(**kwargs):
                export_calls.append(kwargs)
                if export_error is not None:
                    raise RuntimeError(export_error)
                model.temp_input.write_bytes(b"valid exported onnx")
                return str(model.temp_input)

            model.export = export
            return model

        module = type(
            "Ultralytics",
            (),
            {"__version__": "8.3.test", "YOLO": staticmethod(yolo_loader)},
        )
        return module, export_calls

    @staticmethod
    def package_bytes(package):
        return {path.name: path.read_bytes() for path in package.iterdir() if path.is_file()}

    @staticmethod
    def dependency_modules(fake_module):
        return {
            "ultralytics": fake_module,
            "torch": type("Torch", (), {"__version__": "2.test"}),
            "onnx": type("Onnx", (), {"__version__": "1.test"}),
        }

    def test_missing_and_remote_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            exporter.export_yolo("yolo11n.pt")

        missing = self.directory / "missing.pt"
        with self.assertRaisesRegex(ValueError, "does not exist"):
            exporter.export_yolo(missing)

    def test_invalid_output_options_are_rejected_before_export(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            exporter.export_yolo(
                self.input,
                output=self.directory / "model.onnx",
                output_dir=self.directory / "out",
            )

    def test_success_packages_model_labels_and_meta(self):
        fake_module, export_calls = self.fake_ultralytics()

        with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
             patch.object(exporter, "inspect_onnx", return_value=self.inspect_graph()):
            result = exporter.export_yolo(
                self.input,
                output_dir=self.directory / "package",
                imgsz=640,
                opset=17,
            )

        package = self.directory / "package"
        self.assertEqual((package / "yolo11n.onnx").read_bytes(), b"valid exported onnx")
        self.assertEqual((package / "labels.txt").read_text(encoding="utf-8"), "person\ncar\n")
        meta = json.loads((package / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["schema"], exporter.SCHEMA)
        self.assertEqual(meta["task"], "detect")
        self.assertEqual(meta["names"], ["person", "car"])
        self.assertEqual(meta["onnx"]["outputs"][0]["name"], "output0")
        self.assertEqual(meta["export"]["nms"], False)
        self.assertEqual(meta["export"]["end2end"], False)
        self.assertEqual(meta["export"]["precision"], "fp32")
        self.assertEqual(result["onnx"]["sha256"], meta["onnx"]["sha256"])
        self.assertEqual(export_calls[0]["imgsz"], 640)
        self.assertIs(export_calls[0]["dynamic"], False)
        self.assertIs(export_calls[0]["half"], False)
        self.assertIs(export_calls[0]["nms"], False)

    def test_unsupported_task_does_not_publish_output(self):
        fake_module, _ = self.fake_ultralytics(task="segment")
        with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
             self.assertRaisesRegex(ValueError, "detection"):
            exporter.export_yolo(self.input, output_dir=self.directory / "package")

        self.assertFalse((self.directory / "package").exists())

    def test_existing_outputs_remain_on_export_failure(self):
        package = self.directory / "package"
        package.mkdir()
        (package / "yolo11n.onnx").write_bytes(b"existing")
        (package / "labels.txt").write_bytes(b"existing labels")
        (package / "meta.json").write_bytes(b"existing meta")
        original = self.package_bytes(package)

        fake_module, _ = self.fake_ultralytics(export_error="export failed")
        with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
             self.assertRaisesRegex(RuntimeError, "export failed"):
            exporter.export_yolo(self.input, output_dir=package)

        self.assertEqual(self.package_bytes(package), original)

    def test_runtime_options_are_rejected_before_ultralytics_import(self):
        incompatible = [
            ({"imgsz": 320}, "640"),
            ({"opset": 18}, "11 and 17"),
            ({"dynamic": True}, "dynamic"),
            ({"half": True}, "FP32"),
            ({"end2end": True}, "end-to-end"),
            ({"nms": True}, "postprocessing"),
        ]
        for options, message in incompatible:
            with self.subTest(options=options), \
                 patch.object(exporter.importlib, "import_module",
                              side_effect=AssertionError("Ultralytics was imported")) as importer, \
                 self.assertRaisesRegex(ValueError, message):
                exporter.export_yolo(self.input, output_dir=self.directory / "package", **options)
            importer.assert_not_called()

    def test_offline_environment_is_set_before_dependency_imports(self):
        fake_module, _ = self.fake_ultralytics()
        dependencies = self.dependency_modules(fake_module)

        def import_dependency(name):
            self.assertEqual(os.environ.get("YOLO_OFFLINE"), "True")
            self.assertEqual(os.environ.get("ULTRALYTICS_OFFLINE"), "1")
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
            self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")
            return dependencies[name]

        with patch.object(exporter.importlib, "import_module", side_effect=import_dependency), \
             patch.object(exporter, "inspect_onnx", return_value=self.inspect_graph()):
            exporter.export_yolo(self.input, output_dir=self.directory / "package")

    def test_end2end_checkpoint_is_rejected_before_export(self):
        fake_module, export_calls = self.fake_ultralytics(end2end=True)
        package = self.directory / "package"
        with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
             patch.object(exporter, "inspect_onnx") as inspect, \
             self.assertRaisesRegex(ValueError, "end-to-end"):
            exporter.export_yolo(self.input, output_dir=package)

        self.assertEqual(export_calls, [])
        inspect.assert_not_called()
        self.assertFalse(package.exists())

    def test_onnx_must_have_static_fp32_input(self):
        incompatible = [
            (self.inspect_graph(shape=[1, 3, 640, "height"]), "static FP32 shape"),
            (self.inspect_graph(data_type="FLOAT16"), "FP32 values"),
        ]
        for graph, message in incompatible:
            with self.subTest(message=message):
                fake_module, _ = self.fake_ultralytics()
                package = self.directory / f"package-{message.replace(' ', '-')}"
                with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
                     patch.object(exporter, "inspect_onnx", return_value=graph), \
                     self.assertRaisesRegex(ValueError, message):
                    exporter.export_yolo(self.input, output_dir=package)
                self.assertFalse(package.exists())

    def test_names_must_be_bounded_unique_and_continuous(self):
        invalid = [
            ({1: "car"}, "continuous"),
            ({0: "person", 2: "car"}, "continuous"),
            ({0: "person", 0.5: "car"}, "integer indices"),
            ({0: "person", 1: "person"}, "more than once"),
            ({0: "  "}, "blank"),
            ({0: "person\ncar"}, "line breaks"),
            ({0: 7}, "strings"),
        ]
        for names, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                exporter.normalize_names(names)

        self.assertEqual(exporter.normalize_names({1: "car", 0: "person"}),
                         ["person", "car"])
        with self.assertRaisesRegex(ValueError, "1..100000"):
            exporter.normalize_names([str(index) for index in range(100_001)])

    def test_names_cannot_exceed_runtime_label_bytes(self):
        fake_module, _ = self.fake_ultralytics(names={0: "x" * (1024 * 1024)})
        package = self.directory / "package"
        with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
             patch.object(exporter, "inspect_onnx",
                          return_value=self.inspect_graph(output_shape=[1, 5, 8400])), \
             self.assertRaisesRegex(ValueError, "labels.txt exceeds"):
            exporter.export_yolo(self.input, output_dir=package)
        self.assertFalse(package.exists())

    def test_onnx_output_must_match_supported_detection_layout(self):
        incompatible = [
            (self.inspect_graph(output_shape=[1, 6]), "rank-three"),
            (self.inspect_graph(output_shape=[2, 6, 8400]), "batch"),
            (self.inspect_graph(output_shape=[1, 6, "height"]), "static integers"),
            (self.inspect_graph(output_shape=[1, 8, 8400]), "class names"),
            (self.inspect_graph(output_shape=[1, 6, 6]), "ambiguous"),
            (self.inspect_graph(output_shape=[1, 300, 6]), "end-to-end"),
            (self.inspect_graph(output_shape=[1, 10, 6]), "end-to-end"),
            (self.inspect_graph(output_data_type="FLOAT16"), "FP32 values"),
        ]
        for graph, message in incompatible:
            with self.subTest(message=message):
                fake_module, _ = self.fake_ultralytics()
                package = self.directory / f"output-{message.replace(' ', '-')}"
                with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
                     patch.object(exporter, "inspect_onnx", return_value=graph), \
                     self.assertRaisesRegex(ValueError, message):
                    exporter.export_yolo(self.input, output_dir=package)
                self.assertFalse(package.exists())

        for shape in ([1, 6, 10], [1, 7, 10], [1, 10, 7]):
            with self.subTest(valid_shape=shape):
                exporter.validate_output_shape(list(shape), 2)

    def test_onnx_opset_must_match_single_default_domain(self):
        incompatible = [
            ([], "exactly one"),
            ([{"domain": "", "version": 16}], "requested opset 17"),
            ([{"domain": "ai.example", "version": 17}], "default opset domain"),
            ([{"domain": "", "version": 17}, {"domain": "ai.example", "version": 1}],
             "exactly one"),
        ]
        for opsets, message in incompatible:
            with self.subTest(message=message):
                fake_module, _ = self.fake_ultralytics()
                package = self.directory / f"opset-{message.replace(' ', '-')}-{len(opsets)}"
                with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
                     patch.object(exporter, "inspect_onnx",
                                  return_value=self.inspect_graph(opsets=opsets)), \
                     self.assertRaisesRegex(ValueError, message):
                    exporter.export_yolo(self.input, output_dir=package)
                self.assertFalse(package.exists())

    def test_staging_failure_preserves_existing_package(self):
        package = self.directory / "package"
        package.mkdir()
        original = {
            "yolo11n.onnx": b"existing onnx",
            "labels.txt": b"existing labels",
            "meta.json": b"existing meta",
        }
        for name, content in original.items():
            (package / name).write_bytes(content)

        fake_module, _ = self.fake_ultralytics()
        with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
             patch.object(exporter, "inspect_onnx", return_value=self.inspect_graph()), \
             patch.object(exporter.os, "fsync",
                          side_effect=[None, OSError("staging failed")]), \
             self.assertRaisesRegex(OSError, "staging failed"):
            exporter.export_yolo(self.input, output_dir=package)

        self.assertEqual(self.package_bytes(package), original)
        self.assertEqual({path.name for path in package.iterdir()}, set(original))

    def test_partial_replacement_failure_rolls_back_package(self):
        package = self.directory / "package"
        package.mkdir()
        original = {
            "yolo11n.onnx": b"existing onnx",
            "labels.txt": b"existing labels",
            "meta.json": b"existing meta",
        }
        for name, content in original.items():
            (package / name).write_bytes(content)

        real_replace = os.replace
        labels_path = package / "labels.txt"
        failed = False

        def replace_with_failure(source, destination):
            nonlocal failed
            if not failed and Path(destination) == labels_path:
                failed = True
                raise OSError("replacement failed")
            return real_replace(source, destination)

        fake_module, _ = self.fake_ultralytics()
        with patch.dict(sys.modules, self.dependency_modules(fake_module)), \
             patch.object(exporter, "inspect_onnx", return_value=self.inspect_graph()), \
             patch.object(exporter.os, "replace", side_effect=replace_with_failure), \
             self.assertRaisesRegex(OSError, "replacement failed"):
            exporter.export_yolo(self.input, output_dir=package)

        self.assertTrue(failed)
        self.assertEqual(self.package_bytes(package), original)
        self.assertEqual({path.name for path in package.iterdir()}, set(original))


if __name__ == "__main__":
    unittest.main()
