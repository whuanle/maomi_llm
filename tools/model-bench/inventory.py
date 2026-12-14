"""Disk/weight accounting and explicit cache formulas, not inference RAM guesses."""
import argparse
import collections
import json
import math
from pathlib import Path
import struct

from download import read_json, safe_path, write_json


def safetensor_inventory(path):
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if not 2 <= size <= 64 * 1024 * 1024:
            raise ValueError("Safetensors header exceeds inventory bounds")
        header = json.loads(stream.read(size))
    counts = collections.defaultdict(lambda: {"elements": 0, "payloadBytes": 0, "tensors": 0})
    end_limit = path.stat().st_size - size - 8
    ranges = []
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        start, end = tensor["data_offsets"]
        if not 0 <= start <= end <= end_limit:
            raise ValueError("Safetensors range is outside file")
        ranges.append((start, end))
        stats = counts[tensor["dtype"]]
        stats["elements"] += math.prod(tensor["shape"])
        stats["payloadBytes"] += end - start
        stats["tensors"] += 1
    previous = 0
    for start, end in sorted(ranges):
        if start < previous:
            raise ValueError("Overlapping safetensors data")
        previous = end
    return {"dtypes": dict(counts), "storedElements": sum(s["elements"] for s in counts.values()),
            "tensorPayloadBytes": sum(s["payloadBytes"] for s in counts.values()),
            "floatWeightsExpandedToF32Bytes": sum(s["elements"] * 4 for dtype, s in counts.items() if dtype in ("F16", "BF16", "F32")),
            "note": "Counts include all stored tensors, including auxiliary heads, vision encoder and buffers; not necessarily the advertised trainable parameter count."}


def cache_formula(config, task):
    if task == "decision":
        return {"scope": "Embedding/decision inference has no autoregressive decoder KV cache; prefill activations and backend-specific state still consume memory."}
    if config.get("is_encoder_decoder") and "decoder_layers" in config and "d_model" in config:
        per_token = 2 * config["decoder_layers"] * config["d_model"] * 4
        return {"decoderSelfBytesPerOutputTokenF32": per_token, "decoderCrossBytesPerInputTokenF32": per_token,
                "scope": "Payload formula only: 2*K/V * decoder_layers * hidden * 4 bytes. Excludes weights, activations, encoder outputs, logits, allocator and framework."}
    config = config.get("text_config", config)
    if "num_hidden_layers" not in config or "num_attention_heads" not in config or "hidden_size" not in config:
        return None
    types = config.get("layer_types")
    layers = sum(t == "full_attention" for t in types) if types else config["num_hidden_layers"]
    width = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
    kv = config.get("num_key_value_heads", config["num_attention_heads"])
    return {"fullAttentionLayers": layers, "fullAttentionKvBytesPerTokenF32": 2 * layers * kv * width * 4,
            "scope": "Full-attention KV payload only. Excludes linear/recurrent state, vision tokens/activations, weights, logits and framework; encoder embedding models need no decode KV."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", default="G:/models/maomi-bench")
    parser.add_argument("--output", default="artifacts/community-reference/results/resource-inventory.json")
    args = parser.parse_args()
    root = Path(args.model_root)
    catalog = read_json(root / "catalog.lock.json")
    results = []
    for model in catalog["models"]:
        directory = root / model["id"]
        assets = []
        for asset in model["files"]:
            name = asset["file"]
            if not name.endswith((".safetensors", ".bin", ".gguf", ".pdiparams")):
                continue
            path = safe_path(directory, name)
            row = {"file": name, "expectedFileBytes": asset["bytes"], "present": path.exists(), "actualFileBytes": path.stat().st_size if path.exists() else None}
            if path.exists() and name.endswith(".safetensors"):
                row.update(safetensor_inventory(path))
            assets.append(row)
        config_path = directory / "config.json"
        config = read_json(config_path) if config_path.exists() else {}
        results.append({"id": model["id"], "group": model.get("group", model["id"]), "task": model["task"], "weights": assets,
                        "cacheFormula": cache_formula(config, model["task"]), "modelType": config.get("model_type")})
    write_json(args.output, {"scope": "Source weights/disk footprint and mathematical cache payload only. Different formats of the same model are alternatives, never summed as required inference RAM. Actual deployment resources require measured working set/private commit at the intended input length and concurrency.", "results": results})


if __name__ == "__main__":
    main()
