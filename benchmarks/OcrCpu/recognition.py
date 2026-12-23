"""Serial acceptance for PP-OCRv4 FP32. Use a fresh tree for a new measurement."""
from run import A,B,M,D,R,execute,order,run
from data.score import load
import json,os,subprocess,sys

F="rec-accept"
H=A/"http"
targets=["verified","recfinal","ov","ort"]

def framework(task,name,r):
    dest=A/F/f"{task}-{name}-w4t1b1-r{r}"
    samples="lines" if task=="crop" else "pages"
    manifest=order(A/f"data/{samples}.jsonl",r)
    execute(dest,["dotnet",R/"host/Host.dll",task,manifest,"test",dest,D/"rec-static.onnx",M/"det.onnx",4,1,name],
        dict(DOTNET_TieredCompilation="0",DOTNET_ReadyToRun="0",DOTNET_PROCESSOR_COUNT="4"),[2,4,6,8])

def paired():
    for r,engines in enumerate([targets,targets[::-1],["ov","verified","ort","recfinal"]]):
        for task in ["crop","page"]:
            for e in engines:
                if e in ("ov","ort"):framework(task,e,r)
                else:run(F,task,e,4,r=r,split="test",minimum=True)
            a,b=[load(A/F/f"{task}-{e}-w4t1b1-r{r}/rows.jsonl") for e in targets[:2]]
            assert len(a)==len(b)==(100 if task=="page" else 1000)
            assert all(a[i][k]==b[i][k] for i in a for k in ("boxes","text","confidence","scores","ids"))
            print("exact",task,r,flush=True)

def single():
    for r in range(3):
        for e in targets[:2][::1 if r!=1 else -1]:
            run(F,"crop",e,1,r=r,split="test",cpus=(2,))

def probability():
    import hashlib
    folders=[]
    for e in ("legacy-net","v4final-net"):
        run("rec-proof","rec-net",e,4,split="test",dump=True,minimum=True)
        folders.append(A/f"rec-proof/rec-net-{e}-w4t1b1-r0")
    ids=[[json.loads(line)["id"] for line in (d/"rows.jsonl").read_bytes().splitlines()] for d in folders]
    assert len(ids[0])==1000 and ids[0]==ids[1]
    evidence=[]
    for j,item in enumerate(ids[0]):
        before,after=[(d/f"output/{j:06d}.bin").read_bytes() for d in folders]
        assert len(before)==40*6625*4 and before==after,item
        evidence.append(dict(id=item,sha256=hashlib.sha256(after).hexdigest()))
    (A/"rec-proof/probabilities.json").write_text(json.dumps(evidence,indent=1),encoding="utf8")
    print("265,000,000 identical FP32 probabilities",flush=True)

def network():
    for r in range(3):
        for e in ["legacy-net","v4final-net","ov","ort"][::1 if r!=1 else -1]:
            run(F,"rec-net",e,4,1,r,"test",minimum=e.endswith("-net"))

def cross_web():
    serial=load(A/F/"page-verified-w4t1b1-r0/rows.jsonl")
    parent=H/"rec-cross"
    os.environ["DOTNET_ReadyToRun"]="0"
    engines=["recfinal","ov","ort"]
    for r in range(3):
        for e in engines[r:]+engines[:r]:
            d=parent/f"{e}-c8-r{r}"
            external=e!="recfinal"
            if not (d/"summary.json").exists():
                dll=R/"http/OcrHttpReference.dll" if external else H/"recfinal/OcrHttp.dll"
                model=D/"rec-static.onnx" if external else M/"v4.gguf"
                subprocess.run([sys.executable,B/"http/run.py","--mode","v4","--dll",dll,
                   "--out",d,"--round",str(r),"--clients","8","--threads","1","--v4",model,
                   "--det",M/"det.onnx"],env={**os.environ,"OCR_ENGINE":e},check=True)
            rows=load(d/"requests.jsonl")
            assert list(rows)==list(load(A/F/f"page-verified-w4t1b1-r{r}/rows.jsonl"))
            for i,x in rows.items():
                assert x["status"]==200 and len(serial[i]["boxes"])==len(x["output"])
                for y,b in zip(x["output"],serial[i]["boxes"]):
                    assert y["text"]==b["text"] and all(y["box"][k]==b[k] for k in ("x","y","width","height"))
                    if not external:assert y["confidence"]==b["confidence"] and y["box"]["score"]==b["score"]
            print("checked",d,flush=True)

def web():
    os.environ["DOTNET_ReadyToRun"]="0"
    dest=H/"rec-accept"
    serial=A/F/"page-verified-w4t1b1-r0/rows.jsonl"
    subprocess.run([sys.executable,B/"http/matrix.py","--mode","v4","--threads","1","--clients","8",
        "--det",M/"det.onnx","--v4",M/"v4.gguf","--new",H/"recfinal/OcrHttp.dll","--old",H/"dedicated/OcrHttp.dll",
        "--out",dest,"--serial",serial],check=True)
    subprocess.run([sys.executable,B/"http/verify.py","--compare","--out",dest/"rounds.csv",
        "--serial",serial,*sorted(dest.glob("v4-*-c8-r*"))],check=True)

if __name__=="__main__":
    for stage in sys.argv[1:]:
        {"cross_web":cross_web,"probability":probability,"network":network,"paired":paired,"single":single,"web":web}[stage]()
