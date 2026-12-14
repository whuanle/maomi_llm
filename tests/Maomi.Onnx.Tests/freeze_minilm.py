"""Freeze ORT CPU reference outputs for the pinned, unmodified MiniLM ONNX graph."""
import sys
from pathlib import Path

from tokenizers import Tokenizer
from freeze_encoder import check, freeze, retrieval_texts

base = Path("artifacts/models/embedding")
model = base / "onnx/model.onnx"
tokenizer = base / "tokenizer.json"
out = Path(sys.argv[1])
check(model, "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452")
check(tokenizer, "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037")
tok = Tokenizer.from_file(str(tokenizer))
tok.no_truncation()
tok.no_padding()
retrieval = retrieval_texts()
samples = {
    "hello": [tok.encode("Hello, world!")],
    "pair": [tok.encode("The sun is bright.", "It is noon."), tok.encode("Hello!")],
    "medium": [tok.encode(" ".join(["hello"] * 62))],
    "limit": [tok.encode(" ".join(["hello"] * 254))],
    "retrieval": [tok.encode(t) for t in retrieval],
}
freeze(model, out, retrieval, samples)
