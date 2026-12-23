"""One server at a time. Compare versions and the optional decoded RGB storage."""
from fourth import A,B,M,F,H,O,load
from run import R,D
import os,sys,json,subprocess

S=H/"four-accept"
def serve(engine,r,cycles=1,*,directory=S,serial=F,base="recfinal",binary=None,pages=None):
    d=directory/f"{engine}-c8-r{r}-x{cycles}"
    external=engine in ("ov","ort")
    extra=[] if pages is None else ["--pages",str(pages)]
    dll=R/"http/OcrHttpReference.dll" if external else H/(binary or ("recfinal" if engine=="recfinal" else "fourth"))/"OcrHttp.dll"
    if not (d/"summary.json").exists():
        subprocess.run([sys.executable,B/"http/run.py","--mode","v4","--threads", "1","--clients","8",
            "--cycles",str(cycles),"--round",str(r),"--det",M/"det.onnx","--v4",D/"rec-static.onnx" if external else M/"v4.gguf",
            "--dll",dll,"--out",d,*extra],env={**os.environ,"DOTNET_ReadyToRun":"0","OCR_ENGINE":engine,
            "OCR_REUSE_RGB":str(int(engine=="borrowed"))},check=True)
    stats=json.loads((d/"summary.json").read_bytes())
    end=stats["after"]
    assert stats["total"]==stats["success"]==100*cycles and stats["lines"]==2953*cycles
    assert not (end["queued"] or end["active"] or end["pixels"]["current"] or end["permits"]["current"])
    assert not end.get("rgbInUse",0) and end.get("reuseRgb",False)==(engine=="borrowed")
    if engine=="borrowed":assert end["rgbCapacityBytes"]<=64<<20
    if pages is not None:assert end["pages"]==pages
    if external:
        expected=load(A/serial/f"page-{base}-w4t1b1-r{r}/rows.jsonl")
        rows=load(d/"requests.jsonl")
        assert list(rows)==list(expected)
        for i,x in rows.items():
            assert x["status"]==200
            for a,b in zip(x["output"],expected[i]["boxes"],strict=True):
                assert a["text"]==b["text"] and all(a["box"][k]==b[k] for k in ("x","y","width","height"))
    return d

def series(long):
    dirs=[]
    if long:
        for engine in ("fourth","borrowed"):dirs.append(serve(engine,0,24))
    else:
        engines=["recfinal","fourth","borrowed","ov","ort"]
        for r,order in enumerate([engines,engines[::-1],["ov","borrowed","recfinal","ort","fourth"]]):
            for engine in order:
                d=serve(engine,r)
                if engine not in ("ov","ort"):dirs.append(d)
    subprocess.run([sys.executable,B/"http/verify.py","--compare","--out",O/("long.csv" if long else "paired.csv"),
        "--serial",A/F/"page-recfinal-w4t1b1-r0/rows.jsonl",*dirs],check=True)

if __name__=="__main__":
    for name in sys.argv[1:]:
        assert name in ("short","long")
        series(name=="long")
