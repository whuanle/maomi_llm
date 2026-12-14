"""Offline source provenance, profile semantics and write-once output helpers."""
import ast
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

ROOT = Path(__file__).resolve().parents[3]
ASSETS = Path("G:/models/maomi-bench")
LOCK = ASSETS / "translation-community-20261209.lock.json"
REF = ROOT / "artifacts/marian-inference-migration/20261209-01a25999/community-native/m2m100/reference-v1"
CORPUS = ROOT / "artifacts/model-research/translation"
PROFILES = {
    "m2m100-418m": ("facebook/m2m100_418M", "55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636",
                    "d907ea45e4e4b9db163382a6674f6218b3c59566fe06d77f4055c208b4e87ed1"),
    "small100": ("alirezamsh/small100", "8ab680e26a596d2e3d2d2d17ae0f68df1037328c",
                 "dd3b845a36ea4ed90437fd0b9b477e30c21f144d3658679fd5c945e3c96b0fbc"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def checked_source(profile, assets=ASSETS):
    """Copy only locked inputs. HF auto-discovery is confined to the verified snapshot."""
    lock_bytes = LOCK.read_bytes()
    check(hashlib.sha256(lock_bytes).hexdigest() == "558c1b2cbb8bd339a75bb2fe25a72ffb0f001e40907d27b380206f783f35e631",
          "Unrecognized model lock")
    lock = next(m for m in json.loads(lock_bytes)["models"] if m["id"] == profile)
    files = {r["file"]: r for r in lock["files"]}
    check((lock["repo"], lock["revision"], files[lock["weightFile"]]["sha256"]) == PROFILES[profile], "Unexpected source identity")
    with tempfile.TemporaryDirectory(prefix=".source-", dir=Path(__file__).parent) as temporary:
        snapshot = Path(temporary)
        for name, record in files.items():
            source = assets / profile / name
            destination = snapshot / name
            shutil.copyfile(source, destination)
            check(destination.stat().st_size == record["bytes"] and digest(destination) == record["sha256"],
                  f"Source mismatch: {source}")
        yield snapshot, lock


def fix_cpu():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(sys.byteorder == "little", "Fixtures require a little endian CPU")


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def publish_temp(path, temporary):
    """Link the finished file only if the destination is absent, even with concurrent writers."""
    try:
        os.link(temporary, path)
    except FileExistsError:
        check(digest(path) == digest(temporary), f"Refusing to replace different bytes: {path}")


@contextmanager
def staging_path(path):
    """The temporary directory owns the file through flush, close, verification and publication."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".publishing-", dir=path.parent) as temporary:
        yield Path(temporary) / path.name


def write_bytes(path, value):
    with staging_path(path) as temporary:
        with temporary.open("xb") as f:
            f.write(value)
        publish_temp(path, temporary)


def write_json(path, value):
    write_bytes(path, encode_json(value))


def tokenizer_pair(profile, directory):
    stock = M2M100Tokenizer.from_pretrained(str(directory), local_files_only=True)
    if profile != "small100":
        return stock, stock
    # The specific MIT model ships an Apache-licensed tokenizer derivative. Its complete
    # 16KB source was reviewed, including top-level statements and all imports. Never
    # enable trust_remote_code or import unpinned revisions. Compile in memory to avoid
    # creating bytecode in the source snapshot.
    path = directory / "tokenization_small100.py"
    code = path.read_bytes()
    check(hashlib.sha256(code).hexdigest() == "73c8d2405e9c588582434c9f91327127faf133b9f915b203ed07ba4cd0ca9c92", "Unreviewed tokenizer")
    ns = {"__file__": str(path), "__name__": "pinned_small100_reference"}
    exec(compile(ast.parse(code), str(path), "exec"), ns)
    native = ns["SMALL100Tokenizer"].from_pretrained(str(directory), local_files_only=True)
    return native, stock


def select_languages(tokenizer, profile, source, target):
    tokenizer.get_lang_id(source)
    tokenizer.get_lang_id(target)
    if profile == "small100":
        tokenizer.tgt_lang = target
    else:
        tokenizer.src_lang = source
        tokenizer.tgt_lang = target


def specials(profile, tok):
    return {
        "version": 1, "profile": profile, "encoder_language": "target" if profile == "small100" else "source",
        "force_decoder_language": profile != "small100", "bos_id": tok.bos_token_id, "pad_id": tok.pad_token_id,
        "eos_id": tok.eos_token_id, "unk_id": tok.encoder["<unk>"], "decoder_start_id": 2, "vocab_size": 128112,
        "language_ids": tok.lang_code_to_id, "special_token_ids": dict(zip(tok.all_special_tokens, tok.all_special_ids)),
    }


def load_model(directory):
    model, info = M2M100ForConditionalGeneration.from_pretrained(
        str(directory), local_files_only=True, weights_only=True, attn_implementation="eager",
        torch_dtype=torch.float32, output_loading_info=True)
    check(all(not info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), str(info))
    return model.eval()
