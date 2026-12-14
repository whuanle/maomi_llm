"""Freeze raw BGE-small-en-v1.5 ONNX inputs, graph metadata and ORT CPU outputs."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import onnx
from tokenizers import Tokenizer
from freeze_encoder import check, freeze, retrieval_texts

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("directory", type=Path, help="Pinned bge-small-en-v1.5 tokenizer directory")
parser.add_argument("out", type=Path)
args = parser.parse_args()
check(args.model, "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35")
tokenizer = args.directory / "tokenizer.json"
check(tokenizer, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66")
check(args.directory / "vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3")
image = onnx.load(args.model, load_external_data=False)
onnx.checker.check_model(image)


def signature(info):
    tensor = info.type.tensor_type
    return dict(name=info.name, dtype=onnx.TensorProto.DataType.Name(tensor.elem_type),
                shape=[axis.dim_param or axis.dim_value for axis in tensor.shape.dim])


graph = image.graph
manifest = dict(repo="BAAI/bge-small-en-v1.5", revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
                file="onnx/model.onnx", bytes=args.model.stat().st_size,
                sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                ir=image.ir_version, opsets={item.domain: item.version for item in image.opset_import},
                inputs=[signature(item) for item in graph.input], outputs=[signature(item) for item in graph.output],
                nodes=len(graph.node), operators=dict(sorted(Counter(node.op_type for node in graph.node).items())))
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "graph.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
del graph, image
tok = Tokenizer.from_file(str(tokenizer))
tok.no_truncation()
tok.no_padding()
texts = retrieval_texts()
prefix = "Represent this sentence for searching relevant passages: "
samples = {
    "hello": [tok.encode("Hello, world!")],
    "pair": [tok.encode("The sun is bright.", "It is noon."), tok.encode("Hello!")],
    "medium": [tok.encode(" ".join(["hello"] * 62))],
    "limit": [tok.encode(" ".join(["hello"] * 510))],
    "retrieval": [tok.encode(text if i < 12 else prefix + text) for i, text in enumerate(texts)],
}
freeze(args.model, args.out, texts, samples)
