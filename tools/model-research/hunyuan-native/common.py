"""Pinned local Hy-MT3 source, publication and CPU oracle contract."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import zipfile

if not __debug__:
    raise RuntimeError("Qualification requires ordinary Python execution")

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[2]
AREA = ROOT / "artifacts/marian-inference-migration/20261209-01a25999/community-native"
RESEARCH = AREA / "research"
OUT = AREA / "hunyuan"
REF = OUT / "reference-v1"
MODERN = RESEARCH / "modern-runtime"
sys.path.insert(0, str(MODERN))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
sys.dont_write_bytecode = True

SOURCE = Path("G:/models/maomi-bench/hy-mt3-1.8b")
NATIVE = SOURCE / "maomi-hunyuan-bf16"
CATALOG = SOURCE.parent / "translation-community-20261209.lock.json"
CORPUS = ROOT / "artifacts/model-research/translation/evaluation-corpus.jsonl"
CAT_SHA = "558c1b2cbb8bd339a75bb2fe25a72ffb0f001e40907d27b380206f783f35e631"
CORP_SHA = "d9bbf4fefea253612c5d79a573ea5db5f3b9ead04b48e5340e4d1489cf3822e2"
REV = "3e6f986e50bc409f31168973183bf653b236174d"
WEIGHT_SHA = "60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6"
WHEEL_SHA = "def5aac47b28e2f1386fa64f2f458a5474ba7733ab74c1765e7c67a79d1f1cbd"
EOS = 120020
LIMIT = 160
TOL = 0.003
EXACT = 1.0
TEMPLATE = ("Translate the following text into {target}. Note that you should only output the "
            "translated result without any additional explanation:\n\n{source}")
BOS = "<｜hy_begin▁of▁sentence｜>"
USER = "<｜hy_User｜>"
ASSISTANT = "<｜hy_Assistant｜>"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def jsonload(path):
    return json.loads(path.read_bytes())


def publish_file(staged, destination):
    # Hard link is one atomic, no-overwrite operation on both supported local NTFS volumes.
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(staged, destination)
    except FileExistsError:
        check(identity(staged) == identity(destination), f"Frozen file differs: {destination}")


def write_payload(path, writer, opener=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".writing-") as tmp:
        staged = Path(tmp) / "payload"
        with (opener or Path.open)(staged, "xb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        publish_file(staged, path)


def write_json(path, obj):
    write_payload(path, lambda f: f.write(encoded(obj)))


def lock():
    check(digest(CATALOG) == CAT_SHA, "Source catalog changed")
    row, = [r for r in jsonload(CATALOG)["models"] if r["id"] == SOURCE.name]
    check(row["repo"] == "tencent/Hy-MT3-1.8B" and row["revision"] == REV, "Source identity")
    check(len(row["files"]) == len({r["file"] for r in row["files"]}) == 10, "Source allowlist count")
    weight, = [r for r in row["files"] if r["file"] == "model.safetensors"]
    check(weight["sha256"] == WEIGHT_SHA and weight["bytes"] == 3582202056, "Source weight identity")
    return row


@contextlib.contextmanager
def snapshot(source, files, temp_root):
    with tempfile.TemporaryDirectory(dir=temp_root, prefix=".snapshot-") as tmp:
        staged = Path(tmp)
        for row in files:
            name = row["file"]
            check(Path(name).name == name, "Unexpected nested source name")
            target = staged / name
            shutil.copyfile(source / name, target)
            check(identity(target) == {k: row[k] for k in ("bytes", "sha256")}, f"Source mismatch: {name}")
        yield staged


def runtime():
    import torch
    import transformers
    import tokenizers
    import huggingface_hub
    import transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense as modeling
    from tokenizers import tokenizers as extension
    check((torch.__version__, transformers.__version__, tokenizers.__version__, huggingface_hub.__version__)
          == ("2.15.0+cpu", "5.6.0", "0.22.2", "1.33.0"), "Oracle runtime changed")
    wheel = RESEARCH / "transformers-5.6.0-py3-none-any.whl"
    check(digest(wheel) == WHEEL_SHA, "Wheel digest mismatch")
    model_file = Path(modeling.__file__).resolve()
    check(all(Path(m.__file__).resolve().is_relative_to(MODERN) for m in (modeling, tokenizers, huggingface_hub)),
          "Runtime import escaped pinned directory")
    with zipfile.ZipFile(wheel) as archive:
        check(model_file.read_bytes() == archive.read(model_file.relative_to(MODERN).as_posix()), "Imported modeling differs from wheel")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    return {"torch": str(torch.__version__), "torch_config": torch.__config__.show(),
            "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
            "huggingface_hub": huggingface_hub.__version__, "transformers_wheel": identity(wheel),
            "modeling_py": identity(model_file), "tokenizers_extension": identity(Path(extension.__file__)),
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "matmul_precision": torch.get_float32_matmul_precision(), "backend": "CPU eager"}


def load(staged):
    import torch
    from transformers import AutoTokenizer, HunYuanDenseV1ForCausalLM
    tok = AutoTokenizer.from_pretrained(staged, local_files_only=True, trust_remote_code=False)
    model, diagnostics = HunYuanDenseV1ForCausalLM.from_pretrained(
        staged, local_files_only=True, trust_remote_code=False, dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True)
    check(not any(diagnostics.values()), f"Loading diagnostics: {diagnostics}")
    check(model.lm_head.weight is model.model.embed_tokens.weight, "Expected tied embedding/head")
    check(len(list(model.named_parameters())) == 354 and all(p.dtype == torch.float32 and p.device.type == "cpu"
          for p in model.parameters()), "Oracle parameter dtype/device/count")
    model.eval()
    return tok, model, {k: sorted(v) for k, v in diagnostics.items()}


def language_map(staged):
    readme = (staged / "README.md").read_text("utf8")
    part = readme.split("### Supported since Hy-MT2 (33 languages)")[1].split("## Citing Hy-MT3")[0]
    entries = re.findall(r"\| ([^|\n]+?) \| `([a-zA-Z-]+)` \|", part)
    names = {code: name.strip() for name, code in entries}
    check(len(entries) == len(names) == 102 and names["zh"] == "Chinese" and names["zh-TR"] == "Traditional Chinese",
          "Ambiguous published language inventory")
    return names


def prompt(tok, names, source, src, target):
    check(src in names and target in names, "Unpublished language code")
    check(len(source.encode("utf8")) <= 65536, "Source too large")
    normal = tok.backend_tokenizer.normalizer.normalize_str(source)
    check(normal == source and len(normal.encode("utf8")) <= 262144, "Source normalization")
    user = TEMPLATE.format(target=names[target], source=source)
    messages = [{"role": "user", "content": user}]
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    check(rendered == BOS + USER + user + ASSISTANT, "Unexpected prompt rendering")
    ids = tok(rendered, add_special_tokens=False)["input_ids"]
    direct = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True)
    check(ids == direct["input_ids"] and len(ids) <= 512, "Prompt tokenization/length")
    return {"source": source, "sourceLanguage": src, "targetLanguage": target, "prompt": rendered,
            "sourceIds": tok(source, add_special_tokens=False)["input_ids"], "promptIds": ids}


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
