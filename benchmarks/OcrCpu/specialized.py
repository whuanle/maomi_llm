"""Run after building ad246ee as cleanbase and the working copy as dedicated."""
from run import A, B, run
from host_matrix import host
import os, subprocess, sys, hashlib, json

H = A / "http"
cores = (2,4,6,8)
engines = ("cleanbase", "dedicated")

def network():
    for r in range(3):
        for task in ("det-net", "pixels"):
            for e in engines[::1 if r != 1 else -1]:
                run("paired", task, e, 4, r=r, split="test", minimum=True)
            if task == "det-net":
                run("paired", task, "ov", 1, 4, r, "test")
            else:
                host(task, "ov", 4, r, "test")
        for e in engines[::1 if r != 1 else -1]:
            run("single", "det-net", e, cpus=(2,), split="test", r=r)
        run("parallel", "pixels", "dedicated", 1, 4, r, "test")
        run("parallel", "pixels", "dedicated", 2, 2, r, "test", minimum=True)

def external():
    # Alternate 4x1 file-to-text measurements with the original reference host.
    for r in range(3):
        for e in ("ort","verified","ov")[::1 if r!=1 else -1]:
            if e=="verified":run("cross","page",e,4,r=r,split="test",minimum=True)
            else:host("page",e,4,r,"test")
        run("cross","det-net","ort",2,2,r,"test")
    for r in range(3):
        for e in engines[::1 if r!=1 else -1]:
            run("system","det-net",e,4,r=r,split="test",minimum=True,cpus=tuple(range(os.cpu_count())))

def results():
    for r in range(3):
        for task in ("crop","page"):
            for e in engines[::1 if r != 1 else -1]:
                run("paired", task, e, 4, r=r, split="test", minimum=True)

def exact():
    for e in engines:
        run("accuracy", "det-net", e, 4, split="test", dump=True, minimum=True)
        run("receipts", "pixels", e, 4, split="test", data=A/"data/detection.jsonl", minimum=True)
        run("phones", "page", e, 4, split="test", data=A/"data/mobile.jsonl", minimum=True)
    raw = A / "accuracy"
    dirs = [raw / f"det-net-{e}-w4t1b1-r0/output" for e in engines]
    hashes = []
    for p in sorted(dirs[0].glob("*.bin")):
        b = p.read_bytes()
        assert len(b)==640*640*4 and b==(dirs[1]/p.name).read_bytes(),p
        hashes.append(dict(file=p.name,sha256=hashlib.sha256(b).hexdigest()))
    assert len(hashes)==100
    (raw/"identical.json").write_text(json.dumps(hashes,indent=1))

def matrix(*args):
    subprocess.run([sys.executable, B/"http/matrix.py", "--det", A/"models/det.onnx", "--v4", A/"models/v4.gguf", *args],check=True)

def web():
    dll="src/Maomi.LLM.Web/bin/Release/net11.0/Maomi.LLM.Web.dll"
    os.environ.pop("DOTNET_ReadyToRun",None)
    # The original tiny series paired ad246ee with a now retired fixed-worker
    # prototype. Never relabel today's adaptive build as that prototype.
    os.environ.pop("MAOMI_OCR_TINY_SESSIONS",None)
    matrix("--mode","detect","--threads","4","--new",dll,"--old",H/"previous/Maomi.LLM.Web.dll",
           "--clients","1","8","--old-clients","1","8","--out",H/"paired-web")
    os.environ["MAOMI_OCR_TINY_SESSIONS"]="1"
    matrix("--mode","detect","--threads","4","--new",dll,"--clients","1","8","--out",H/"exclusive")

def adaptive():
    dll="src/Maomi.LLM.Web/bin/Release/net11.0/Maomi.LLM.Web.dll"
    os.environ.pop("MAOMI_OCR_TINY_SESSIONS",None)
    os.environ.pop("DOTNET_ReadyToRun",None)
    matrix("--mode","detect","--threads","4","--new",dll,"--out",H/"adaptive")

def http():
    os.environ["DOTNET_ReadyToRun"]="0"
    matrix("--mode","v4","--new",H/"dedicated/OcrHttp.dll","--clients","8","--out",H/"full",
           "--serial",A/"paired/page-cleanbase-w4t1b1-r0/rows.jsonl")

if __name__=="__main__":
    for stage in sys.argv[1:]:
        {"external":external,"network":network,"results":results,"exact":exact,"web":web,"adaptive":adaptive,"http":http}[stage]()
