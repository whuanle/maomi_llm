"""Fourth-round serialized acceptance. Use fresh artifact directories."""
import csv,hashlib,json,os,subprocess,sys
import recognition as previous
from run import A,B,M,run
from data.score import load

F="four-accept"
H=A/"http"
O=B/"fourth"
O.mkdir(exist_ok=True)
previous.F=F

def proof(name="fourth-net",folder="four-proof"):
    run(folder,"rec-net",name,4,split="test",dump=True,minimum=True)
    d=A/f"{folder}/rec-net-{name}-w4t1b1-r0"
    with (B/"recognition/probabilities.csv").open() as f:
        checks=list(csv.DictReader(f))
    ids=list(load(d/"rows.jsonl"))
    assert len(ids)==len(checks)==1000
    for i,item in enumerate(ids):
        data=(d/f"output/{i:06d}.bin").read_bytes()
        assert item==checks[i]["id"] and len(data)==1060000 and hashlib.sha256(data).hexdigest()==checks[i]["sha256"],item
    print("1000 matching probability files",flush=True)

def rounds(task, *, folder=F, versions=("recfinal","fourth"), networks=("v4final-net","fourth-net"), rgb=True):
    previous.F=folder
    network=task=="rec-net"
    single=task=="single"
    if single:task="crop"
    workers=1 if single else 4
    engines=[*(networks if network else versions),"ov","ort"]
    if single:engines=engines[:2]
    if task=="page" and rgb:engines.append("borrowed")
    for r in range(3):
        order=[engines,engines[::-1],engines[2:]+engines[:2]][r]
        for e in order:
            # Keep all engines on the same allocating decoder for the framework comparison.
            os.environ["OCR_REUSE_RGB"]="1" if e=="borrowed" else "0"
            if e in ("ov","ort") and not network:
                previous.framework(task,e,r)
            else:
                run(folder,task,e,workers,r=r,split="test",minimum=not single and e not in ("ov","ort"),
                    cpus=(2,) if single else (2,4,6,8))
        if not network:
            ref=None
            for e in engines:
                rows=load(A/folder/f"{task}-{e}-w{workers}t1b1-r{r}/rows.jsonl")
                if ref is None:ref=rows
                assert list(rows)==list(ref)
                for i,x in rows.items():
                    assert x["text"]==ref[i]["text"] and x["ids"]==ref[i]["ids"]
                    if e not in ("ov","ort"):
                        assert all(x[k]==ref[i][k] for k in ("scores","boxes","confidence"))
                    if task=="page":
                        for a,b in zip(x["boxes"],ref[i]["boxes"],strict=True):
                            assert all(a[k]==b[k] for k in ("x","y","width","height","text","rawWidth"))

if __name__=="__main__":
    for stage in sys.argv[1:]:
        if stage=="proof":proof()
        else:rounds(stage)
