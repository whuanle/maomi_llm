"""Owned offline Index reference primitives; never imported by production."""
if not __debug__:
    raise RuntimeError("Index qualification rejects optimized Python before task I/O")
import ast
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[2]
OUT = ROOT / "artifacts/marian-inference-migration/20261209-01a25999/community-native/index"
RESEARCH = OUT.parent / "research"
SOURCE = Path("G:/models/maomi-bench/index-translate-2b")
NATIVE = SOURCE / "maomi-indextranslate-bf16"
ENV = ROOT / "artifacts/model-research/translation/venv"
CORPUS = ROOT / "artifacts/model-research/translation/evaluation-corpus.jsonl"
CATALOG = SOURCE.parent / "translation-community-20261209.lock.json"
CAT_SHA = "558c1b2cbb8bd339a75bb2fe25a72ffb0f001e40907d27b380206f783f35e631"
CORP_SHA = "d9bbf4fefea253612c5d79a573ea5db5f3b9ead04b48e5340e4d1489cf3822e2"
CLIENT_SHA = "f3693c1104dda2739875619a6c69c88b9b2c51ec0d8fa2147b4b1c8d66d7f0d5"
REV = "9bc08445315723eb9b77d1b93505915eb03c3f01"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def identity(path):
    with Path(path).open("rb") as f:
        return dict(bytes=os.fstat(f.fileno()).st_size,sha256=hashlib.file_digest(f,"sha256").hexdigest())

def encoded(data):
    return (json.dumps(data,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf8")

def write(path,data):
    with Path(path).open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

def dump(path,data):
    write(path,encoded(data))

def inventory(root,skip_site=False):
    result = {}
    for current,dirs,files in os.walk(root):
        current = Path(current)
        if skip_site and current == root:
            dirs[:] = [d for d in dirs if d.lower() != "site-packages"]
        for name in dirs:
            p = current/name
            require(not p.is_symlink() and not p.is_junction(),"Linked implementation directory "+str(p))
        for name in files:
            p = current/name
            require(not p.is_symlink(),"Linked implementation file "+str(p))
            result[p.relative_to(root).as_posix()] = identity(p)
    return result

def source_lock():
    require(identity(CATALOG)["sha256"] == CAT_SHA,"Catalog changed")
    row, = [r for r in json.loads(CATALOG.read_bytes())["models"] if r["id"] == SOURCE.name]
    require(row["repo"] == "IndexTeam/Index-Translate-2B" and row["revision"] == REV,"Source revision")
    require(len(row["files"]) == len({r["file"] for r in row["files"]}) == 10,"Ten original allowlist")
    for e in row["files"]:
        p = SOURCE/e["file"]
        require(not Path(e["file"]).is_absolute() and p.resolve().is_relative_to(SOURCE.resolve()),"Unsafe original")
        require(identity(p) == {k:e[k] for k in ("bytes","sha256")},"Original changed "+e["file"])
    require(identity(CORPUS)["sha256"] == CORP_SHA,"Truth corpus changed")
    require(identity(RESEARCH/"index-client-source-v1/translate.py")["sha256"] == CLIENT_SHA,"Client changed")
    return row

def snapshot(row,dest):
    dest.mkdir()
    for e in row["files"]:
        shutil.copyfile(SOURCE/e["file"],dest/e["file"])
        require(identity(dest/e["file"]) == {k:e[k] for k in ("bytes","sha256")},"Snapshot differs")

def images():
    psapi = ctypes.WinDLL("psapi",use_last_error=True)
    kernel = ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    process = kernel.GetCurrentProcess()
    enum = psapi.EnumProcessModules
    enum.argtypes = [wintypes.HANDLE,ctypes.POINTER(wintypes.HMODULE),wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
    enum.restype = wintypes.BOOL
    getname = psapi.GetModuleFileNameExW
    getname.argtypes = [wintypes.HANDLE,wintypes.HMODULE,wintypes.LPWSTR,wintypes.DWORD]
    getname.restype = wintypes.DWORD
    modules = (wintypes.HMODULE*2048)()
    needed = wintypes.DWORD()
    require(enum(process,modules,ctypes.sizeof(modules),ctypes.byref(needed)),"DLL enumeration")
    require(needed.value <= ctypes.sizeof(modules),"DLL enumeration overflow")
    paths = set()
    for handle in modules[:needed.value//ctypes.sizeof(wintypes.HMODULE)]:
        b = ctypes.create_unicode_buffer(32768)
        require(0 < getname(process,handle,b,len(b)) < len(b),"DLL name")
        paths.add(str(Path(b.value).resolve()))
    return sorted(paths)

def origins():
    modules = {}
    for name,m in list(sys.modules.items()):
        p = vars(m).get("__file__") if m else None
        if name.startswith(("torch.ops","torch.classes")) and p in ("_ops.py","_classes.py"):
            p = vars(sys.modules[type(m).__module__])["__file__"]
        if p:
            modules[name] = str(Path(p).resolve())
    return dict(modules=modules,images=images(),sysPath=list(sys.path))

def attest(observed,receipt):
    def bound(p):
        path = Path(p)
        if p in receipt["externalFiles"]:
            return identity(path) == receipt["externalFiles"][p]
        for key,root in receipt["roots"].items():
            root = Path(root)
            if path.is_relative_to(root):
                rel = path.relative_to(root).as_posix()
                return rel in receipt["trees"][key] and identity(path) == receipt["trees"][key][rel]
        return False
    for name,p in observed["modules"].items():
        require(bound(p),"Unbound imported implementation "+name+": "+p)
    for p in observed["images"]:
        require(bound(p),"Unbound loaded image "+p)

def client_namespace(path):
    # Read the complete pinned official client as data; execute only its constant
    # map and the reviewed plain-prompt/cleanup functions, without imports/main.
    require(identity(path)["sha256"] == CLIENT_SHA,"Client snapshot changed")
    tree = ast.parse(path.read_text("utf8"))
    selected = []
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(n,ast.Name) and n.id == "LANG_NAMES" for n in node.targets):
            selected.append(node)
        if isinstance(node,ast.FunctionDef) and node.name in ("trans_prompt","strip_think"):
            selected.append(node)
    require(len(selected) == 3,"Reviewed client nodes")
    ns = {"sys":sys}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),"exec"),ns)
    require(len(ns["LANG_NAMES"]) == 32,"Client language count")
    return ns

def header(path):
    with Path(path).open("rb") as f:
        n, = struct.unpack("<Q",f.read(8))
        require(n <= 2**24,"Header bound")
        h = json.loads(f.read(n))
        h.pop("__metadata__",None)
        return h,8+n

def raw_tensor(t):
    import torch
    return t.detach().contiguous().view(torch.uint8).numpy().tobytes()

def prompt(tok,client,text,src="en",target="zh"):
    require(type(text) is str and bool(text.strip()),"Blank source")
    require(len(text.encode("utf8",errors="strict")) <= 65536,"Raw UTF8 bound")
    names = client["LANG_NAMES"]
    require(src is None or type(src) is str,"Source language type")
    require(type(target) is str and target.lower() in names,"Unsupported target")
    source = None if src is None or src.lower() in ("","auto") else src.lower()
    require(source is None or source in names,"Unsupported source; arbitrary official-client fallback is excluded")
    normalized = tok.backend_tokenizer.normalizer.normalize_str(text)
    require(len(normalized.encode("utf8")) <= 262144,"NFC UTF8 bound")
    content = client["trans_prompt"](text,target,source)
    rendered = tok.apply_chat_template([dict(role="user",content=content)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids = tok.encode(rendered,add_special_tokens=False)
    template_encoded = tok.apply_chat_template([dict(role="user",content=content)],tokenize=True,add_generation_prompt=True,enable_thinking=False)
    require(ids == template_encoded["input_ids"] and template_encoded["attention_mask"] == [1]*len(ids),"Template tokenization and explicit source mask")
    require(len(ids) <= 512,"Formatted token bound")
    return dict(source=text,normalizedSource=normalized,strippedSource=text.strip(),sourceLanguage=source,targetLanguage=target.lower(),
                promptContent=content,prompt=rendered,promptIds=ids,rawSourceIds=tok.encode(text,add_special_tokens=False),
                sourceIds=tok.encode(text.strip(),add_special_tokens=False))
