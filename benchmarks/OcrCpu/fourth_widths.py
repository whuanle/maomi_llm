"""Correctness only. Sweep all 321 possible padding boundaries and irregular suffixes."""
from array import array
from fourth import A,O,run,load,json,hashlib,csv
from random import Random

def create(name="four-widths"):
    rng=Random(20261222)
    folder=A/name
    folder.mkdir(exist_ok=True)
    items=[]
    def sample(key,x,split="test"):
        raw=x.tobytes()
        path=folder/(key+".bin")
        path.write_bytes(raw)
        items.append(dict(id=key,split=split,path=path.name,sha256=hashlib.sha256(raw).hexdigest()))
    random=array("f",(rng.uniform(-1,1) for _ in range(144*320)))
    sample("warm",random,"warm")
    for width in range(321):
        x=random[:]
        zeros=array("f",[0.])*(320-width)
        for k in range(144):
            x[k*320+width:(k+1)*320]=zeros
        sample(f"width-{width}",x)
    for width in (3,35,79,138,237,270,289,319):
        for mode in ("sign","row","last"):
            x=random[:]
            for k in range(144):
                start=width if mode!="row" else min(320,width+k%19)
                v=(k%7-3)*.25 if mode=="row" else (-0.0 if k%2==0 else 0.0)
                x[k*320+start:(k+1)*320]=array("f",[v])*(320-start)
            if mode=="last":x[-1]=1.0
            if mode=="sign":x[-1]=-0.0
            sample(f"{mode}-{width}",x)
    manifest=folder/"manifest.jsonl"
    manifest.write_text("".join(json.dumps(x)+"\n" for x in items),encoding="utf8")
    return manifest

def verify(names=("v4final-net","fourth-net"),prefix="four",out=O):
    manifest=create(prefix+"-widths")
    dirs=[]
    for engine in names:
        run(prefix+"-edge","rec-net",engine,4,split="test",data=manifest,dump=True,minimum=True)
        dirs.append(A/f"{prefix}-edge/rec-net-{engine}-w4t1b1-r0")
    indices=[list(load(d/"rows.jsonl")) for d in dirs]
    assert len(indices[0])==345 and indices[0]==indices[1]
    with (out/"boundaries.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["id","sha256"])
        for i,key in enumerate(indices[0]):
            x,y=[(d/f"output/{i:06d}.bin").read_bytes() for d in dirs]
            assert len(x)==1060000 and x==y,key
            w.writerow([key,hashlib.sha256(x).hexdigest()])
    print("Exact:",len(indices[0]),"tensors")
if __name__=="__main__":
    verify()
    from fourth_recovery import check
    check()
