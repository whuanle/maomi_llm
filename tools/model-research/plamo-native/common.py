"""Offline PLaMo source reference primitives. No production inference code."""
if not __debug__:
    raise RuntimeError("PLaMo qualification rejects optimized Python before task I/O")
import ast
import ctypes
from ctypes import wintypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[2]
OUT = ROOT / "artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo"
RESEARCH = OUT.parent / "research"
SOURCE = Path("G:/models/maomi-bench/plamo-3-translate-0.8b")
NATIVE = SOURCE / "maomi-plamo-bf16"
CORPUS = ROOT / "artifacts/model-research/translation/evaluation-corpus.jsonl"
ENV = ROOT / "artifacts/model-research/translation/venv"
CATALOG = SOURCE.parent / "translation-community-20261209.lock.json"
CAT_SHA = "558c1b2cbb8bd339a75bb2fe25a72ffb0f001e40907d27b380206f783f35e631"
CORP_SHA = "d9bbf4fefea253612c5d79a573ea5db5f3b9ead04b48e5340e4d1489cf3822e2"
PREP_SHA = "f9b809b1396b4eab13c257e9f7100a08769198d1cd256a391be55f1cac4e6987"
REV = "81cf269eda669a128657aae7337fe6518eda772a"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def identity(path):
    with Path(path).open("rb") as f:
        return {"bytes": os.fstat(f.fileno()).st_size, "sha256": hashlib.file_digest(f,"sha256").hexdigest()}

def encoded(data):
    return (json.dumps(data,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf8")

def write(path,data):
    with Path(path).open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

def dump(path,data):
    write(path,encoded(data))

def inventory(root, skip_site=False):
    result = {}
    for current, dirs, files in os.walk(root):
        current = Path(current)
        if skip_site and current == root:
            dirs[:] = [d for d in dirs if d.lower() != "site-packages"]
        for name in dirs:
            p = current/name
            require(not p.is_symlink() and not p.is_junction(),"Linked dependency directory: "+str(p))
        for name in files:
            p = current/name
            require(not p.is_symlink(),"Linked dependency file: "+str(p))
            result[p.relative_to(root).as_posix()] = identity(p)
    return result

def source_lock():
    require(identity(CATALOG)["sha256"] == CAT_SHA,"Source catalog changed")
    row, = [r for r in json.loads(CATALOG.read_bytes())["models"] if r["id"] == SOURCE.name]
    require(row["repo"] == "pfnet/plamo-3-translate-0.8b" and row["revision"] == REV,"Wrong source")
    require(len(row["files"]) == len({r["file"] for r in row["files"]}) == 13,"Allowlist count")
    # Complete verification must precede the first copy and custom-code import.
    for entry in row["files"]:
        relative = Path(entry["file"])
        require(not relative.is_absolute() and (SOURCE/relative).resolve().is_relative_to(SOURCE.resolve()),"Unsafe source allowlist")
        require(identity(SOURCE/entry["file"]) == {k:entry[k] for k in ("bytes","sha256")},"Source changed: "+entry["file"])
    require(identity(CORPUS)["sha256"] == CORP_SHA,"Truth corpus changed")
    return row

def snapshot(row,dest):
    dest.mkdir()
    for entry in row["files"]:
        (dest/entry["file"]).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(SOURCE/entry["file"],dest/entry["file"])
        require(identity(dest/entry["file"]) == {k:entry[k] for k in ("bytes","sha256")},"Snapshot differs")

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
    for h in modules[:needed.value//ctypes.sizeof(wintypes.HMODULE)]:
        b = ctypes.create_unicode_buffer(32768)
        require(0 < getname(process,h,b,len(b)) < len(b),"DLL origin")
        paths.add(str(Path(b.value).resolve()))
    return sorted(paths)

def origins():
    modules = {}
    for name,m in list(sys.modules.items()):
        path = vars(m).get("__file__") if m else None
        if name.startswith(("torch.ops","torch.classes")) and path in ("_ops.py","_classes.py"):
            path = vars(sys.modules[type(m).__module__])["__file__"]
        if path:
            modules[name] = str(Path(path).resolve())
    return {"modules":modules,"images":images(),"sysPath":list(sys.path)}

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
        require(bound(p),"Unbound loaded DLL "+p)

def load_modules(stage):
    allowed = {"enum","math","warnings","typing","torch","transformers","json","os","re","shutil","numpy","numba"}
    result = []
    for name in ("modeling_plamo","tokenization_plamo"):
        path = stage/(name+".py")
        for n in ast.walk(ast.parse(path.read_text("utf8"))):
            imports = [p.name for p in n.names] if isinstance(n,ast.Import) else [n.module] if isinstance(n,ast.ImportFrom) else []
            require(all(p and p.split(".")[0] in allowed for p in imports),"Unreviewed custom import")
        spec = importlib.util.spec_from_file_location("maomi_reference_"+name,path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        require(Path(module.__file__).resolve() == path.resolve(),"Custom origin drift")
        result.append(module)
    return result

def languages(stage):
    section = (stage/"README.md").read_text("utf8").split("## Supported Languages")[1]
    pairs = re.findall(r"\|\s*([^|\n]+?)\s*\|\s*`([a-z-]+)`",section)
    result = {code:name.strip() for name,code in pairs}
    require(len(result) == 53 and {"zh-hans","zh-hant"} <= result.keys(),"Language inventory")
    return result

def prompt(tok,names,text,src="en",target="zh-hans"):
    require(isinstance(text,str) and bool(text.strip()),"Blank source")
    require("<|plamo:" not in text,"Reserved source")
    raw = text.encode("utf8",errors="strict")
    require(len(raw) <= 65536 and len(raw) <= 262144,"Source UTF8 bound")
    src = "ja-easy" if src == "ja(easy)" else src
    target = "ja-easy" if target == "ja(easy)" else target
    require(src is None or src in names or src == "ja-easy","Unsupported source language")
    require(target in names or target == "ja-easy","Unsupported target language")
    kw = dict(source_lang=src,target_lang=target,add_generation_prompt=True)
    messages = [{"role":"user","content":text}]
    rendered = tok.apply_chat_template(messages,tokenize=False,**kw)
    ids = tok.apply_chat_template(messages,tokenize=True,**kw)
    require(ids == tok(rendered,add_special_tokens=False)["input_ids"] and ids[0] == 1,"PFML tokenization/BOS")
    require(len(ids) <= 512,"Formatted token bound")
    return dict(source=text,sourceLanguage=src,targetLanguage=target,prompt=rendered,promptIds=ids,
                sourceIds=tok(text,add_special_tokens=False)["input_ids"])

def raw_tensor(t):
    import torch
    return t.detach().contiguous().view(torch.uint8).numpy().tobytes()

def header(path):
    with Path(path).open("rb") as f:
        n, = struct.unpack("<Q",f.read(8))
        require(n <= 2**24,"Header bound")
        h = json.loads(f.read(n))
        h.pop("__metadata__",None)
        return h,8+n
