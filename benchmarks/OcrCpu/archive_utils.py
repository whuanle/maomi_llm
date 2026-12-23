"""Shared checks for the local OCR audit archives."""
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib, json, subprocess

def git(*args):
    return subprocess.check_output(["git",*args])
def sha(b):
    return hashlib.sha256(b).hexdigest()
def archive(path,items):
    assert items and len(items)==len(set(items))
    sums={name:sha(data) for name,data in items.items()}
    with ZipFile(path,"w",ZIP_DEFLATED,compresslevel=7) as z:
        for name,data in sorted(items.items()):
            assert not name.startswith("/") and ".." not in name.split("/")
            z.writestr(name,data)
        z.writestr("assets.sha256","".join(f"{h}  {n}\n" for n,h in sorted(sums.items())))
    with ZipFile(path) as z:
        assert not z.testzip()
        assert all(sha(z.read(n))==h for n,h in sums.items())
    print(path,len(items),path.stat().st_size,sha(path.read_bytes()))

def reviewed(p):
    name=p.as_posix()
    return (name in ("Maomi.LLM.slnx","docs/model-cpu-optimization.md") or
        name.startswith(("benchmarks/OcrCpu/","src/Maomi.LLM.Runtime.Ocr.","src/Maomi.LLM.Runtime.Onnx/",
                         "src/Maomi.LLM.Web/","tests/Maomi.LLM.Ocr.")))
def records(p):
    with p.open(encoding="utf-8-sig") as f:
        for line in f:yield json.loads(line)
def select(x,fields):
    return {k:x[k] for k in fields.split() if k in x}


def overlay(site,groups,count):
    from pathlib import Path
    base = git("rev-parse","ad246ee").decode().strip()
    assert git("rev-parse","HEAD").decode().strip() == base
    assert git("-C",str(site),"rev-parse","HEAD").decode().startswith("d0fb092")
    files = {"BASE.txt":("Overlay maomi_llm/ on "+base+" and maomi-docs/docs/ on d0fb092.\n").encode()}
    for name in git("ls-files","-mo","--exclude-standard","-z").decode().split("\0"):
        if not name:
            continue
        p = Path(name)
        assert reviewed(p) and p.suffix in (".md",".cs",".csproj",".slnx",".py",".csv",".json"),p
        files["maomi_llm/"+name] = p.read_bytes()
    pages = [site/"04-ocr.md"]
    for group in groups:
        for pattern in ("images/ocr-{}-*.svg","data/ocr-{}-*.csv","data/ocr-{}-quality.json"):
            pages.extend(site.glob(pattern.format(group)))
    assert len(pages) == count
    for p in pages:
        files["maomi-docs/docs/zh/maomi_runtime/"+p.relative_to(site).as_posix()] = p.read_bytes()

    return files
