"""Convert a local Ultralytics YOLO .pt checkpoint to an ONNX deployment model.

This tool does not download models or accept model names such as "yolo11n.pt".
The input must be an existing local file. It also keeps export work in a
temporary directory, so failed exports do not create or replace deployment files.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any


SCHEMA = "maomi-yolo-onnx-export-v1"
RUNTIME_IMAGE_SIZE = 640
ONNX_FLOAT = 1
MINIMUM_OPSET = 11
MAXIMUM_OPSET = 17
MAXIMUM_CLASS_NAMES = 100_000
MAXIMUM_LABELS_BYTES = 1024 * 1024
MAXIMUM_METADATA_BYTES = 1024 * 1024
MAXIMUM_OUTPUT_ELEMENTS = 2_147_483_647
MAXIMUM_OUTPUT_DIMENSION = MAXIMUM_CLASS_NAMES + 5
OFFLINE_ENVIRONMENT = {
    "YOLO_OFFLINE": "True",
    "ULTRALYTICS_OFFLINE": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def require(condition: bool, message: str) -> None:
    """Integrity checks must survive -O, -OO and PYTHONOPTIMIZE."""
    if not condition:
        raise ValueError(message)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_names(raw: Any) -> list[str]:
    if isinstance(raw, dict):
        indexed: list[tuple[int, Any]] = []
        for key, name in raw.items():
            require(type(key) is int or isinstance(key, str) and key.isdecimal(),
                    "YOLO class dictionary keys must be nonnegative integer indices.")
            index = int(key)
            require(index >= 0, "YOLO class dictionary indices must be nonnegative.")
            indexed.append((index, name))
        indexed.sort(key=lambda item: item[0])
        require([index for index, _ in indexed] == list(range(len(indexed))),
                "YOLO class dictionary indices must be continuous from zero.")
        raw_names = [name for _, name in indexed]
    elif isinstance(raw, (list, tuple)):
        raw_names = list(raw)
    else:
        raise ValueError("The YOLO checkpoint does not contain usable class names.")

    require(0 < len(raw_names) <= MAXIMUM_CLASS_NAMES,
            f"YOLO class names must contain 1..{MAXIMUM_CLASS_NAMES} entries.")
    names: list[str] = []
    unique: set[str] = set()
    for raw_name in raw_names:
        require(isinstance(raw_name, str), "YOLO class names must be strings.")
        name = raw_name
        require(bool(name.strip()), "YOLO class names cannot be blank.")
        require("\r" not in name and "\n" not in name,
                "YOLO class names cannot contain line breaks.")
        require(name not in unique, f"YOLO class name '{name}' occurs more than once.")
        unique.add(name)
        names.append(name)
    return names


def dimension_name(dim: Any) -> str | int:
    dim_param = getattr(dim, "dim_param", "")
    if dim_param:
        return str(dim_param)
    dim_value = getattr(dim, "dim_value", 0)
    return int(dim_value)


def inspect_onnx(path: Path) -> dict[str, Any]:
    try:
        onnx = importlib.import_module("onnx")
    except ImportError as error:
        raise RuntimeError(
            "ONNX verification requires the 'onnx' package. Install Ultralytics export dependencies and rerun."
        ) from error

    model = onnx.load(str(path))
    onnx.checker.check_model(model)

    inputs = []
    for tensor in model.graph.input:
        shape = [dimension_name(dim) for dim in tensor.type.tensor_type.shape.dim]
        elem_type = int(tensor.type.tensor_type.elem_type)
        inputs.append({
            "name": tensor.name,
            "shape": shape,
            "elem_type": elem_type,
            "data_type": onnx.TensorProto.DataType.Name(elem_type),
        })

    outputs = []
    for tensor in model.graph.output:
        shape = [dimension_name(dim) for dim in tensor.type.tensor_type.shape.dim]
        elem_type = int(tensor.type.tensor_type.elem_type)
        outputs.append({
            "name": tensor.name,
            "shape": shape,
            "elem_type": elem_type,
            "data_type": onnx.TensorProto.DataType.Name(elem_type),
        })

    opsets = [{"domain": item.domain, "version": item.version} for item in model.opset_import]
    return {"inputs": inputs, "outputs": outputs, "opsets": opsets}


def is_fp32_tensor(tensor: Any) -> bool:
    if not isinstance(tensor, dict):
        return False
    if "elem_type" in tensor and tensor["elem_type"] != ONNX_FLOAT:
        return False
    if "data_type" in tensor and tensor["data_type"] != "FLOAT":
        return False
    return "elem_type" in tensor or "data_type" in tensor


def validate_onnx_contract(graph: Any, class_names: list[str], requested_opset: int) -> None:
    require(isinstance(graph, dict), "ONNX inspection did not return a model graph description.")
    inputs = graph.get("inputs")
    require(isinstance(inputs, list) and len(inputs) == 1,
            "ONNX export must contain exactly one input tensor.")
    model_input = inputs[0]
    require(isinstance(model_input, dict)
            and model_input.get("shape") == [1, 3, RUNTIME_IMAGE_SIZE, RUNTIME_IMAGE_SIZE],
            "ONNX input must have static FP32 shape [1,3,640,640].")
    require(is_fp32_tensor(model_input), "ONNX input must use FP32 values.")
    require(isinstance(model_input.get("name"), str) and bool(model_input["name"].strip()),
            "ONNX input tensor must have a nonblank name.")

    outputs = graph.get("outputs")
    require(isinstance(outputs, list) and len(outputs) == 1,
            "ONNX export must contain exactly one output tensor.")
    model_output = outputs[0]
    require(isinstance(model_output, dict), "ONNX output tensor must have a tensor description.")
    require(is_fp32_tensor(model_output), "ONNX output must use FP32 values.")
    require(isinstance(model_output.get("name"), str) and bool(model_output["name"].strip()),
            "ONNX output tensor must have a nonblank name.")
    validate_output_shape(model_output.get("shape"), len(class_names))

    opsets = graph.get("opsets")
    require(isinstance(opsets, list) and len(opsets) == 1,
            "ONNX export must contain exactly one default-domain opset import.")
    default_opset = opsets[0]
    require(isinstance(default_opset, dict) and default_opset.get("domain") == "",
            "ONNX export must use only the default opset domain.")
    require(type(default_opset.get("version")) is int and
            default_opset["version"] == requested_opset,
            f"ONNX graph opset must match the requested opset {requested_opset}.")


def validate_output_shape(shape: Any, class_count: int) -> None:
    require(isinstance(shape, list) and len(shape) == 3,
            "ONNX output must have static rank-three detection shape.")
    require(all(type(dimension) is int and dimension > 0 for dimension in shape),
            "ONNX output shape must contain only positive static integers.")
    require(shape[0] == 1, "ONNX output batch must be 1.")
    require(all(dimension <= MAXIMUM_OUTPUT_DIMENSION for dimension in shape),
            f"ONNX output dimensions cannot exceed {MAXIMUM_OUTPUT_DIMENSION}.")
    require(int(shape[0]) * int(shape[1]) * int(shape[2]) <= MAXIMUM_OUTPUT_ELEMENTS,
            f"ONNX output element count cannot exceed {MAXIMUM_OUTPUT_ELEMENTS}.")

    first_dimension, second_dimension = shape[1], shape[2]
    no_objectness_features = class_count + 4
    objectness_features = class_count + 5
    layouts: list[str] = []
    if first_dimension == no_objectness_features:
        layouts.append("channel-major")
    if second_dimension == no_objectness_features:
        layouts.append("proposal-major")
    if first_dimension == objectness_features:
        layouts.append("channel-major-with-objectness")
    if second_dimension == objectness_features:
        layouts.append("proposal-major-with-objectness")

    if not layouts:
        if second_dimension == 6:
            raise ValueError(f"YOLOv10 end-to-end output shape {shape} is not supported.")
        raise ValueError(f"ONNX output shape {shape} does not match {class_count} class names.")
    require(len(layouts) == 1,
            f"ONNX output shape {shape} is ambiguous for {class_count} class names.")
    require(not (layouts[0].startswith("proposal-major") and second_dimension == 6),
            f"ONNX proposal-major output shape {shape} is ambiguous with unsupported end-to-end output.")


def is_end2end_model(model: Any) -> bool:
    candidates = (model, getattr(model, "model", None))
    return any(candidate is not None and bool(getattr(candidate, "end2end", False))
               for candidate in candidates)


def resolve_output(input_path: Path, output: Path | None, output_dir: Path | None) -> tuple[Path, Path]:
    if output is not None and output_dir is not None:
        raise ValueError("Use --output or --output-dir, not both.")

    if output is not None:
        onnx_path = output.expanduser().resolve()
        require(onnx_path.suffix.lower() == ".onnx", "--output must end with .onnx")
        return onnx_path.parent, onnx_path

    if output_dir is not None:
        directory = output_dir.expanduser().resolve()
    else:
        directory = (input_path.parent / f"{input_path.stem}-onnx").resolve()
    return directory, (directory / f"{input_path.stem}.onnx").resolve()


def stage_bytes(path: Path, content: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def publish_package(files: list[tuple[Path, bytes]]) -> None:
    require(files, "Cannot publish an empty YOLO package.")
    destinations = [destination for destination, _ in files]
    require(len(set(destinations)) == len(destinations),
            "YOLO package destinations must be unique.")
    directory = destinations[0].parent
    require(all(destination.parent == directory for destination in destinations),
            "YOLO package files must share one output directory.")
    directory_existed = directory.exists()
    require(not directory_existed or directory.is_dir(),
            f"YOLO output path is not a directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)

    transaction_directory = Path(tempfile.mkdtemp(prefix=".maomi-yolo-package-", dir=directory))
    staged: list[tuple[Path, Path]] = []
    backups: dict[Path, Path | None] = {}
    published: list[Path] = []
    preserve_transaction = False
    try:
        for index, (destination, content) in enumerate(files):
            staged_path = transaction_directory / f"{index}.staged"
            stage_bytes(staged_path, content)
            staged.append((destination, staged_path))

        for index, destination in enumerate(destinations):
            if destination.exists() or destination.is_symlink():
                require(destination.is_file() and not destination.is_symlink(),
                        f"YOLO package target must be a regular file: {destination}")
                backup_path = transaction_directory / f"{index}.backup"
                shutil.copy2(destination, backup_path)
                backups[destination] = backup_path
            else:
                backups[destination] = None

        try:
            for destination, staged_path in staged:
                os.replace(staged_path, destination)
                published.append(destination)
        except BaseException as publication_error:
            rollback_errors: list[tuple[Path, BaseException]] = []
            for destination in reversed(published):
                backup_path = backups[destination]
                try:
                    if backup_path is None:
                        destination.unlink(missing_ok=True)
                    else:
                        os.replace(backup_path, destination)
                except BaseException as rollback_error:
                    rollback_errors.append((destination, rollback_error))
            if rollback_errors:
                preserve_transaction = True
                failed = ", ".join(str(path) for path, _ in rollback_errors)
                raise RuntimeError(
                    f"YOLO package publication failed and rollback could not restore: {failed}. "
                    f"Backups remain in {transaction_directory}."
                ) from publication_error
            raise
    finally:
        if not preserve_transaction:
            shutil.rmtree(transaction_directory, ignore_errors=True)
        if not directory_existed and directory.exists():
            try:
                directory.rmdir()
            except OSError:
                pass


def export_yolo(
    input: str | Path,
    *,
    output: str | Path | None = None,
    output_dir: str | Path | None = None,
    imgsz: int = RUNTIME_IMAGE_SIZE,
    opset: int = 17,
    dynamic: bool = False,
    simplify: bool = True,
    half: bool = False,
    end2end: bool = False,
    nms: bool = False,
) -> dict[str, Any]:
    input_path = Path(input).expanduser()
    require(input_path.suffix.lower() == ".pt", "Input must be a local .pt checkpoint.")
    require(input_path.is_file(), f"Local YOLO checkpoint does not exist: {input_path}")
    input_path = input_path.resolve()
    require(input_path.is_file(), f"Local YOLO checkpoint does not exist: {input_path}")
    require(type(imgsz) is int and imgsz == RUNTIME_IMAGE_SIZE,
            "--imgsz must be exactly 640 for the YOLO runtime.")
    require(type(opset) is int and MINIMUM_OPSET <= opset <= MAXIMUM_OPSET,
            "--opset must be between 11 and 17.")
    require(dynamic is False, "--dynamic must be False for the YOLO runtime.")
    require(half is False, "--half must be False; the YOLO runtime requires FP32.")
    require(end2end is False, "--end2end must be False; end-to-end YOLO exports are unsupported.")
    require(nms is False, "--nms must be False; runtime-side postprocessing is required.")

    directory, onnx_path = resolve_output(
        input_path,
        None if output is None else Path(output),
        None if output_dir is None else Path(output_dir),
    )

    os.environ.update(OFFLINE_ENVIRONMENT)
    try:
        ultralytics = importlib.import_module("ultralytics")
    except ImportError as error:
        raise RuntimeError(
            "YOLO export requires 'ultralytics'. Install it in the export Python environment and rerun."
        ) from error

    source_sha256 = file_sha256(input_path)

    with tempfile.TemporaryDirectory(prefix="maomi-yolo-export-") as temporary:
        temporary_directory = Path(temporary)
        temporary_input = temporary_directory / input_path.name
        shutil.copy2(input_path, temporary_input)

        try:
            model = ultralytics.YOLO(str(temporary_input))
        except Exception as error:
            raise RuntimeError(f"Failed to load the local YOLO checkpoint: {error}") from error

        task = str(getattr(model, "task", "detect")).lower()
        require(task == "detect", f"Only YOLO detection checkpoints are supported by this tool; task={task}")

        raw_names = getattr(model, "names", None)
        names = normalize_names(raw_names)
        require(names, "The YOLO checkpoint contains no class names.")
        require(not is_end2end_model(model),
                "The YOLO checkpoint uses an unsupported end-to-end detection head.")

        try:
            export_result = model.export(
                format="onnx",
                imgsz=imgsz,
                opset=opset,
                dynamic=dynamic,
                simplify=simplify,
                half=half,
                device="cpu",
                nms=nms,
            )
        except Exception as error:
            raise RuntimeError(f"Ultralytics ONNX export failed: {error}") from error

        candidates = [Path(export_result)] if export_result else []
        candidates.extend(temporary_directory.rglob("*.onnx"))
        exported_candidates = []
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() == ".onnx":
                resolved = candidate.resolve()
                if resolved not in exported_candidates:
                    exported_candidates.append(resolved)

        require(len(exported_candidates) == 1, "ONNX export did not produce exactly one local ONNX file.")
        exported = exported_candidates[0]

        graph = inspect_onnx(exported)
        validate_onnx_contract(graph, names, opset)
        onnx_bytes = exported.read_bytes()

    ultralytics_version = getattr(ultralytics, "__version__", "unknown")
    try:
        torch = importlib.import_module("torch")
        torch_version = getattr(torch, "__version__", "unknown")
    except ImportError:
        torch_version = "unknown"
    try:
        onnx = importlib.import_module("onnx")
        onnx_version = getattr(onnx, "__version__", "unknown")
    except ImportError:
        onnx_version = "unknown"

    meta: dict[str, Any] = {
        "schema": SCHEMA,
        "task": "detect",
        "names": names,
        "source": {
            "name": input_path.name,
            "bytes": input_path.stat().st_size,
            "sha256": source_sha256,
        },
        "onnx": {
            "name": onnx_path.name,
            "bytes": len(onnx_bytes),
            "sha256": hashlib.sha256(onnx_bytes).hexdigest(),
            **graph,
        },
        "export": {
            "format": "onnx",
            "imgsz": [imgsz, imgsz],
            "opset": opset,
            "dynamic": dynamic,
            "simplify": simplify,
            "half": half,
            "end2end": end2end,
            "device": "cpu",
            "nms": nms,
            "precision": "fp32",
        },
        "versions": {
            "ultralytics": str(ultralytics_version),
            "torch": str(torch_version),
            "onnx": str(onnx_version),
        },
    }

    labels_bytes = ("\n".join(names) + "\n").encode("utf-8")
    require(len(labels_bytes) <= MAXIMUM_LABELS_BYTES,
            f"labels.txt exceeds the {MAXIMUM_LABELS_BYTES}-byte runtime limit.")
    meta_bytes = (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    require(len(meta_bytes) <= MAXIMUM_METADATA_BYTES,
            f"meta.json exceeds the {MAXIMUM_METADATA_BYTES}-byte runtime limit.")

    publish_package([
        (onnx_path, onnx_bytes),
        (directory / "labels.txt", labels_bytes),
        (directory / "meta.json", meta_bytes),
    ])

    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a local Ultralytics YOLO .pt detection checkpoint to ONNX.",
    )
    parser.add_argument("--input", required=True, type=Path, help="Existing local .pt checkpoint")
    parser.add_argument("--output", type=Path, help="Exact output .onnx path")
    parser.add_argument("--output-dir", type=Path, help="Output directory; defaults to <checkpoint>-onnx")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Square export image size (only 640 is supported)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (11..17)")
    parser.add_argument("--dynamic", action="store_true", help="Export a dynamic batch/height/width ONNX graph")
    parser.add_argument("--no-simplify", action="store_true", help="Disable onnx-simplifier")
    parser.add_argument("--half", action="store_true", help="Export FP16 weights where supported")
    parser.add_argument("--end2end", action="store_true", help="Request unsupported end-to-end export")
    parser.add_argument("--nms", action="store_true", help="Request unsupported embedded NMS")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        export_yolo(
            args.input,
            output=args.output,
            output_dir=args.output_dir,
            imgsz=args.imgsz,
            opset=args.opset,
            dynamic=args.dynamic,
            simplify=not args.no_simplify,
            half=args.half,
            end2end=args.end2end,
            nms=args.nms,
        )
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
