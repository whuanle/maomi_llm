"""Offline MiniLM export. Declared gguf dependency; no downloads or research imports."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import struct
import numpy as np
import gguf

POLICY = "rank2-learned-matrices-including-embeddings-and-pooler;rank1-bias-and-layernorm-f32"
SOURCE = json.loads(Path(__file__).with_name("minilm_source.json").read_text(encoding="utf-8"))

def verified_sources(directory):
    result = {}
    for name, (length, digest) in SOURCE["files"].items():
        path = directory / name
        data = path.read_bytes()
        if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Source length/SHA256 mismatch: {path}")
        result[name] = data
    return result

def tensors_from_safetensors(data):
    # Minimal closed-format reader. F32/I64 only, source bytes are SHA-pinned first.
    length = struct.unpack_from("<Q", data)[0]
    header = json.loads(data[8:8+length]); payload = memoryview(data)[8+length:]
    for name, item in header.items():
        if name == "__metadata__":
            continue
        dtype = {"F32": "<f4", "I64": "<i8"}[item["dtype"]]
        start, end = item["data_offsets"]
        value = np.frombuffer(payload[start:end], dtype=dtype).reshape(item["shape"])
        yield name, value

def pack_q8(value):
    blocks = value.reshape(-1, 32)
    d = np.max(np.abs(blocks), axis=1) / np.float32(127)
    # ggml reference computes reciprocal in F32, then multiplies before roundf.
    inverse = np.zeros_like(d)
    np.divide(np.float32(1), d, out=inverse, where=d != 0)
    scaled = blocks * inverse[:, None]
    q = (np.sign(scaled) * np.floor(np.abs(scaled) + np.float32(.5))).astype(np.int8)
    result = np.empty((len(blocks), 34), dtype=np.uint8)
    result[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    result[:, 2:] = q.view(np.uint8)
    return result.reshape(value.shape[0], -1)

def export(sources, output, precision):
    dest = output / f"minilm-l6-v2-{precision}.gguf"
    if dest.exists():
        raise FileExistsError(f"Refusing overwrite: {dest}")
    profile = f"maomi.minilm-l6-v2.{precision}.v1"
    writer = gguf.GGUFWriter(str(dest), "maomibert")
    writer.add_name(profile); writer.add_string("maomi.profile", profile)
    writer.add_string("maomi.source_sha256", SOURCE["files"]["model.safetensors"][1])
    writer.add_string("general.license", "apache-2.0")
    # Preserve the historical F32 ordering and exact compact JSON bytes.
    config = json.loads(sources["config.json"]); tokenizer = json.loads(sources["tokenizer.json"])
    writer.add_array("tokenizer.ggml.tokens", sources["vocab.txt"].decode("utf-8").splitlines())
    writer.add_string("tokenizer.ggml.model", "bert")
    for key, value in [("bos",101),("eos",102),("padding",0),("unknown",100)]:
        writer.add_uint32(f"tokenizer.ggml.{key}_token_id", value)
    writer.add_string("maomi.bert_config", json.dumps(config,separators=(",",":")))
    writer.add_uint32("maomi.max_tokens",256)
    writer.add_string("maomi.pooling","attention-mask-mean-including-special-tokens-l2-normalized")
    writer.add_string("maomi.tokenizer_rules",json.dumps({k:tokenizer[k] for k in ["normalizer","pre_tokenizer","post_processor","added_tokens"]},ensure_ascii=False,separators=(",",":")))
    if precision != "f32":
        writer.add_uint32("maomi.schema_version",1)
        writer.add_string("maomi.storage_policy", POLICY)
        if precision == "q8_0":
            writer.add_uint32("general.quantization_version",2)
    maps = {}; integers = {}; storage = {}
    for i, (key,value) in enumerate(tensors_from_safetensors(sources["model.safetensors"])):
        shape = list(value.shape)
        if np.issubdtype(value.dtype,np.integer):
            integers[key] = {"logical_shape":shape,"dtype":str(value.dtype),"values":value.tolist()}
            maps[key] = {"integer_metadata":key,"logical_shape":shape,"source_dtype":str(value.dtype)}
            continue
        name = f"t{i}"; encoding = "f32"
        if value.ndim == 2 and precision == "f16":
            packed = value.astype("<f2"); encoding = "f16"
            writer.add_tensor(name,packed)
        elif value.ndim == 2 and precision == "q8_0":
            packed = pack_q8(value); encoding = "q8_0"
            writer.add_tensor(name,packed,raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            packed = np.ascontiguousarray(value,dtype=np.float32)
            writer.add_tensor(name,packed)
        maps[key] = {"tensor":name,"logical_shape":shape,"source_dtype":str(value.dtype)}
        storage[key] = {"encoding":encoding,"bytes":packed.nbytes,"logical_shape":shape}
    writer.add_string("maomi.integer_constants",json.dumps(integers,separators=(",",":")))
    writer.add_string("maomi.tensor_map",json.dumps(maps,separators=(",",":")))
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if precision == "f32" and digest != "a479633e1b70d61f6cecc720542e0e7aeaa4c7dae021c526a7be855223d6b62f":
        raise ValueError("F32 byte reproduction failed")
    return {"profile":profile,"path":dest.name,"bytes":dest.stat().st_size,"sha256":digest,
            "storage_policy": "all-f32" if precision == "f32" else POLICY,"tensors":storage}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--precision",choices=["f32","f16","q8_0","all"],required=True)
    args = parser.parse_args()
    if importlib.metadata.version("gguf") != "0.19.0":
        raise ValueError("Requires locked gguf 0.19.0")
    sources = verified_sources(args.model_dir.resolve())
    args.output_dir.mkdir(parents=True,exist_ok=True)
    manifest = args.output_dir / "minilm-packed-manifest.json"
    if manifest.exists():
        raise FileExistsError(f"Refusing overwrite: {manifest}")
    models = [export(sources,args.output_dir,p) for p in (["f32","f16","q8_0"] if args.precision == "all" else [args.precision])]
    result = {"source":SOURCE,"gguf_version":"0.19.0","exporter_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"models":models}
    manifest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    for model in models:
        print(json.dumps({k:v for k,v in model.items() if k != "tensors"}))

if __name__ == "__main__":
    main()
