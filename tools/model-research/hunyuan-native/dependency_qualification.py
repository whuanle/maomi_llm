"""Prospective source replay with whole-environment file inventories. Run with the original venv, -I -B."""
if not __debug__:
    raise RuntimeError("Dependency qualification rejects optimized Python before task I/O")

import argparse
import ctypes
from ctypes import wintypes
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import uuid

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[2]
AREA = ROOT / "artifacts/marian-inference-migration/20261209-01a25999/community-native"
HY = AREA / "hunyuan"
V1 = HY / "reference-v1"
V2 = HY / "qualification-v2"
RECEIPT = V2 / "dependency-receipt.json"
V1_SHA = "61392f8783cd0f464f0be5cadc8da3f750108b41887c2b7c63bfabae734fbec5"
MODERN = AREA / "research/modern-runtime"
ENV = ROOT / "artifacts/model-research/translation/venv"
BASE = Path(sys.base_prefix)
TREES = {"modern": MODERN, "venv-site": ENV/"Lib/site-packages", "stdlib": BASE/"Lib",
         "python-dlls": BASE/"DLLs", "oracle-tools": TOOLS}
STAGES = ("predictions", "fixtures", "codec_bounds", "export")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def signature(path):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return [size, sha]


def frozen(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory)/"payload"
        with temp.open("xb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            require(signature(temp) == signature(path), "Frozen dependency artifact differs: " + str(path))


def read(path):
    return json.loads(path.read_bytes())


def tree(root, skip_base_site=False):
    entries = {}
    def failed(error):
        raise error
    for current, dirs, files in os.walk(root, onerror=failed):
        current = Path(current)
        if skip_base_site and current == root:
            dirs[:] = [name for name in dirs if name.lower() != "site-packages"]
        for name in dirs:
            path = current / name
            require(not path.is_symlink() and not path.is_junction(), "Unbound linked directory: " + str(path))
        for name in files:
            path = current / name
            require(not path.is_symlink(), "Unbound linked file: " + str(path))
            entries[path.relative_to(root).as_posix()] = signature(path)
    return entries


def check_tree(root, expected, skip_base_site=False):
    actual = tree(root, skip_base_site)
    changed = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    require(not (changed or missing or extra), f"Inventory differs in {root}: changed={changed[:4]}, missing={missing[:4]}, added={extra[:4]}")


def loaded_images():
    # Enumerate actual loaded images, including DLLs loaded through ctypes and CPU kernels.
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    process = kernel.GetCurrentProcess()
    enum = psapi.EnumProcessModules
    enum.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    enum.restype = wintypes.BOOL
    filename = psapi.GetModuleFileNameExW
    filename.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    filename.restype = wintypes.DWORD
    capacity = 512
    while True:
        modules = (wintypes.HMODULE * capacity)()
        needed = wintypes.DWORD()
        require(enum(process,modules,ctypes.sizeof(modules),ctypes.byref(needed)), "Cannot enumerate process DLLs")
        count = needed.value // ctypes.sizeof(wintypes.HMODULE)
        if count <= capacity:
            break
        capacity = count + 16
    result = set()
    for handle in modules[:count]:
        buffer = ctypes.create_unicode_buffer(32768)
        length = filename(process, handle, buffer, len(buffer))
        require(0 < length < len(buffer), "Cannot resolve process DLL path")
        result.add(str(Path(buffer.value).resolve()))
    return sorted(result)


def origins():
    modules = {}
    synthetic = {}
    for name, module in list(sys.modules.items()):
        path = vars(module).get("__file__") if module is not None else None
        # Torch creates dispatcher namespace modules in memory. Their relative __file__ markers
        # identify the registered namespace class, not a source file in the working directory.
        owner = type(module).__module__
        if (name == "torch.ops" or name.startswith("torch.ops.")) and path == "_ops.py" and owner == "torch._ops":
            synthetic[name] = owner
            path = vars(sys.modules[owner])["__file__"]
        if (name == "torch.classes" or name.startswith("torch.classes.")) and path == "_classes.py" and owner == "torch._classes":
            synthetic[name] = owner
            path = vars(sys.modules[owner])["__file__"]
        if path:
            modules[name] = str(Path(path).resolve())
    return {"modules":modules,"syntheticTorchNamespaces":synthetic,"images":loaded_images(),"searchPath":list(sys.path)}


def roots_and_setup():
    require(sys.flags.isolated and sys.dont_write_bytecode and Path(sys.prefix) == ENV, "Use the pinned venv with -I -B")
    require(Path.cwd().resolve() == ROOT,"Run in the repository root")
    require(signature(V1/"index.json")[1] == V1_SHA,"Frozen v1 index digest changed")
    sys.path.insert(0,str(TOOLS))
    import common
    require(sys.path[:2] == [str(MODERN),str(TOOLS)],"Unexpected oracle path precedence")
    allowed = {MODERN,TOOLS,ENV,ENV/"Lib/site-packages",BASE,BASE/"Lib",BASE/"DLLs",BASE/"python312.zip"}
    require(all(Path(p) in allowed for p in sys.path),"Unexpected Python import-search root")
    return common


def representative(common):
    import torch
    import sacrebleu
    import fixtures
    import export
    import codec_bounds
    import predictions
    common.runtime()
    lock = common.lock()
    with common.snapshot(common.SOURCE,lock["files"],HY) as stage, torch.inference_mode():
        tok, model, _ = common.load(stage)
        names = common.language_map(stage)
        row = predictions.predict(tok,model,names,"Hello, world!","en","zh",limit=2)
        require(row["generatedTokenIds"] == [17687,common.EOS],"Representative forward changed")
    for metric in (sacrebleu.metrics.BLEU(tokenize="zh"),sacrebleu.metrics.CHRF(word_order=0)):
        metric.corpus_score(["测试。"],[["测试。"]])
    return origins()


def matches_origin(path, receipt):
    p = Path(path)
    if path in receipt["externalFiles"]:
        return True
    for key, root in TREES.items():
        if p.is_relative_to(root) and p.relative_to(root).as_posix() in receipt["trees"][key]:
            return True
    return False


def attest_origins(observed,receipt):
    require(observed["searchPath"] == receipt["probe"]["searchPath"],"Search path drift")
    for name,path in observed["modules"].items():
        if name == "__main__":
            continue
        require(matches_origin(path,receipt),f"Unpinned import {name} at {path}")
        prior = receipt["probe"]["modules"].get(name)
        require(prior in (None,path),f"Changed import origin {name}: {path}, expected {prior}")
    for path in observed["images"]:
        require(matches_origin(path,receipt),"Unpinned loaded image: "+path)


def direct_candidates():
    # CPython also searches these non-package roots. Bind direct importable files, startup configuration,
    # and native binaries. Active packages below Lib and both site roots are fully inventoried.
    paths = {ENV/"pyvenv.cfg",Path(sys.executable),BASE/"python.exe",Path(__file__).resolve()}
    for root in (BASE,ENV):
        paths.update(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in
                     (".py",".pyc",".pyd",".dll",".zip","._pth",".pth"))
        for child in root.iterdir():
            if child.is_dir():
                paths.update(p for p in child.glob("__init__.*") if p.is_file())
    return paths


def distributions():
    return {key:sorted((d.metadata["Name"],d.version,str(d._path)) for d in importlib.metadata.distributions(path=[str(root)]))
            for key,root in (("modern",MODERN),("venv",TREES["venv-site"]))}


def capture(common):
    observed = representative(common)
    external = direct_candidates() | {Path(p) for p in observed["images"]}
    trees = {}
    for key,root in TREES.items():
        trees[key] = tree(root, key == "stdlib")
        print("Pinned", key, len(trees[key]),"files",flush=True)
    data = {"schema":"maomi-hunyuan-dependencies-v2","sourceIndexSha256":V1_SHA,
            "roots":{k:str(p) for k,p in TREES.items()},"trees":trees,"probe":observed,
            "directCandidates":sorted(str(p) for p in direct_candidates()),
            "externalFiles":{str(p):signature(p) for p in external},"distributions":distributions(),
            "exclusion":"The base Conda Lib/site-packages directory is outside this isolated venv search path. "
                        "All files under the private runtime and venv site-packages are included, including .pyc, "
                        "unlisted files, third-party extension binaries, BLAS DLLs and distribution RECORD files.",
            "chronology":"Captured before the v2 qualification replay. Previously omitted v1 dependency bytes were not measured retroactively."}
    attest_origins(observed,data)
    frozen(RECEIPT,data)
    print("Prospective receipt",signature(RECEIPT),flush=True)


def accepted(expected):
    require(expected and signature(RECEIPT)[1] == expected,"Unexpected dependency receipt SHA-256")
    receipt = read(RECEIPT)
    require(receipt["sourceIndexSha256"] == V1_SHA and receipt["roots"] ==
            {key:str(path) for key,path in TREES.items()},"Wrong source/index or environment roots")
    return receipt


def verify(receipt):
    require(receipt["directCandidates"] == sorted(str(p) for p in direct_candidates()), "Importable root file inventory changed")
    for key,path in TREES.items():
        check_tree(path,receipt["trees"][key],key=="stdlib")
    for path,meta in receipt["externalFiles"].items():
        require(signature(Path(path)) == meta,"Changed external executable or DLL: "+path)
    print("Verified dependency receipt file trees, native images and search roots",flush=True)


def replay(common, stage,receipt,run):
    from seal import verify as verify_v1
    verify_v1(V1_SHA)
    require(stage in STAGES,"Unknown original stage")
    script = TOOLS/(stage+".py")
    frozen(run/"entry.json",{"argv":[str(script)],"digest":signature(script),
           "execution":"runpy.run_path(source, run_name='__main__') in a fresh isolated pinned interpreter",
           "sourceIndexSha256":V1_SHA,"dependencyReceiptSha256":signature(RECEIPT)[1]})
    sys.argv = [str(script)]
    runpy.run_path(str(script),run_name="__main__")
    observed = origins()
    attest_origins(observed,receipt)
    frozen(run/"actual-origins.json",observed)
    verify_v1(V1_SHA)
    print("Passed unchanged original entry point and immutable v1 comparison:",stage,flush=True)


def controls(receipt,run):
    results = []
    def reject(label,operation):
        try:
            operation()
        except ValueError as error:
            results.append({"test":label,"rejection":str(error)})
        else:
            raise ValueError("Negative control accepted: "+label)
    root = TREES["venv-site"]
    with tempfile.TemporaryDirectory(dir=run) as temporary:
        dest = Path(temporary)/"sacrebleu"
        shutil.copytree(root/"sacrebleu",dest)
        meta = Path(temporary)/"sacrebleu-2.5.1.dist-info"
        shutil.copytree(root/meta.name,meta)
        expected = {k.removeprefix("sacrebleu/"):v for k,v in receipt["trees"]["venv-site"].items() if k.startswith("sacrebleu/")}
        check_tree(dest,expected)
        version = importlib.metadata.Distribution.at(meta).version
        for name in ("metrics/bleu.py","metrics/chrf.py","tokenizers/tokenizer_zh.py"):
            path = dest/name
            original = path.read_bytes()
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            require(importlib.metadata.Distribution.at(meta).version == version == "2.5.1","Control changed version")
            reject("same-version implementation mutation "+name,lambda:check_tree(dest,expected))
            path.write_bytes(original)
        (dest/"shadow.py").write_bytes(b"# added module")
        reject("additional unlisted module",lambda:check_tree(dest,expected))
        reject("outside-root origin",lambda:attest_origins(dict(receipt["probe"],modules={"sacrebleu":str(dest/"__init__.py")}),receipt))
    for option in ("-O","-OO"):
        command = [sys.executable,"-I","-B",option,str(Path(__file__).resolve()),"worker","verify"]
        ran = subprocess.run(command,capture_output=True,text=True)
        require(ran.returncode != 0 and "Dependency qualification rejects optimized Python" in ran.stderr,"Optimized bypass")
        results.append(dict(test=option,command=command,exitCode=ran.returncode,stderr=ran.stderr))
    frozen(run/"negative-controls.json",results)
    print("Passed",len(results),"negative controls",flush=True)


def launcher(args):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = V2/"runs"/(stamp+"-"+args.phase+"-"+uuid.uuid4().hex[:8])
    run.mkdir(parents=True)
    command = [sys.executable,"-I","-B","-u",str(Path(__file__).resolve()),"worker",args.phase,"--run",str(run)]
    if args.sha:
        command.extend(["--sha",args.sha])
    frozen(run/"command.json",dict(command=command,cwd=os.getcwd(),tool=signature(Path(__file__)),started=stamp))
    print(run,flush=True)
    with (run/"stdout.log").open("xb") as stdout,(run/"stderr.log").open("xb") as stderr:
        result = subprocess.run(command,stdout=stdout,stderr=stderr)
    frozen(run/"result.json",dict(exitCode=result.returncode,ended=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           files={p.name:signature(p) for p in run.iterdir() if p.is_file()}))
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("run","worker"))
    parser.add_argument("phase",choices=("capture","verify","controls",*STAGES))
    parser.add_argument("--sha")
    parser.add_argument("--run",type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        return launcher(args)
    common = roots_and_setup()
    if args.phase == "capture":
        capture(common)
    else:
        receipt = accepted(args.sha)
        if args.phase == "verify":
            verify(receipt)
        elif args.phase == "controls":
            controls(receipt,args.run)
        else:
            replay(common,args.phase,receipt,args.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
