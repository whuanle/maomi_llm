"""Data-only verification: reads JSON and hashes files; never imports or executes family helpers."""
if not __debug__:
    raise RuntimeError("PLaMo qualification rejects optimized Python before task I/O")
import hashlib
import json
import os
from pathlib import Path
import sys

def require(ok,message):
    if not ok:
        raise ValueError(message)

def identity(p):
    with Path(p).open("rb") as f:
        return {"bytes":os.fstat(f.fileno()).st_size,"sha256":hashlib.file_digest(f,"sha256").hexdigest()}

def main():
    require(len(sys.argv) == 3,"Usage: verify.py reference-directory expected-index-sha256")
    root = Path(sys.argv[1]).resolve()
    require(identity(root/"index.json")["sha256"] == sys.argv[2],"Reference index digest changed")
    index = json.loads((root/"index.json").read_bytes())
    expected_files = set(index["files"])|{"index.json"}
    require({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == expected_files,"Reference file set drift")
    for rel,meta in index["files"].items():
        p = (root/rel).resolve()
        require(p.is_relative_to(root) and identity(p) == meta,"Reference payload drift "+rel)
    tools = Path(__file__).resolve().parent
    for rel,meta in index["tools"].items():
        require(Path(rel).name == rel and identity(tools/rel) == meta,"Helper bytes changed "+rel)
    receipt = json.loads((root/"dependency-receipt.json").read_bytes())
    for key,folder in receipt["roots"].items():
        folder = Path(folder)
        actual = {}
        for current,dirs,files in os.walk(folder):
            current = Path(current)
            if key == "stdlib" and current == folder:
                dirs[:] = [d for d in dirs if d.lower() != "site-packages"]
            for d in dirs:
                require(not (current/d).is_symlink() and not (current/d).is_junction(),"Linked dependency")
            for name in files:
                p = current/name
                require(not p.is_symlink(),"Linked dependency")
                actual[p.relative_to(folder).as_posix()] = identity(p)
        require(actual == receipt["trees"][key],"Dependency inventory drift "+key)
        print("Verified data-only",key,len(actual),flush=True)
    for p,meta in receipt["externalFiles"].items():
        require(identity(p) == meta,"External interpreter/DLL drift "+p)
    source = Path("G:/models/maomi-bench/plamo-3-translate-0.8b")
    for row in index["source"]["files"]:
        require(not Path(row["file"]).is_absolute() and (source/row["file"]).resolve().is_relative_to(source.resolve()) and identity(source/row["file"]) == {k:row[k] for k in ("bytes","sha256")},"Original source drift")
    export = json.loads((root/"export-manifest.json").read_bytes())
    require(identity(export["path"]) == export["derivedFile"],"Derived model drift")
    require(identity(Path(export["path"]).parent/"export-manifest.json") == export["manifest"],"Derived manifest drift")
    corpus = tools.parents[2]/"artifacts/model-research/translation/evaluation-corpus.jsonl"
    require(identity(corpus) == index["corpus"],"Original corpus drift")
    print("PASS data-only reference, helpers, dependencies, source, corpus and derived bytes",flush=True)

if __name__ == "__main__":
    main()
