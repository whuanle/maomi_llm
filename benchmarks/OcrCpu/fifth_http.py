"""Same four cores, eight clients. Vary page admission independently of network changes."""
import subprocess,sys
from fifth import A,B,F,H,O,ACCEPT,FINAL
from fourth_http import serve
S=H/"five-accept"

def series(engine_name="fifth",directory=S,folder=F,out=O):
    dirs=[]
    engines=["fourth",engine_name,"two","ov","ort"]
    for r,order in enumerate((engines,engines[::-1],["ov","two","fourth","ort",engine_name])):
        for engine in order:
            d=serve(engine,r,directory=directory,serial=folder,base="fourth",
                    binary=engine_name if engine=="two" else engine,pages=2 if engine=="two" else 4)
            if engine not in ("ov","ort"):dirs.append(d)
    subprocess.run([sys.executable,B/"http/verify.py","--compare","--out",out/"paired.csv",
        "--serial",A/folder/"page-fourth-w4t1b1-r0/rows.jsonl",*dirs],check=True)

def sustained(engine="fifth",folder=F,out=O):
    previous=H/"four-accept/fourth-c8-r0-x24"
    if not (previous/"summary.json").exists():
        previous=serve("fourth",0,cycles=24,directory=H/"five-long",serial=F,base="fourth",binary="fourth",pages=4)
    d=serve(engine,0,cycles=24,directory=H/"five-long",serial=folder,base="fourth",binary=engine,pages=4)
    subprocess.run([sys.executable,B/"http/verify.py","--compare","--out",out/"long.csv",
        "--serial",A/folder/"page-fourth-w4t1b1-r0/rows.jsonl",previous,d],check=True)

if __name__=="__main__":
    for stage in sys.argv[1:] or ["short"]:
        {"short":series,"long":sustained,"final":lambda:series("f5addr",H/ACCEPT,ACCEPT,FINAL),
         "endurance":lambda:sustained("f5addr",ACCEPT,FINAL)}[stage]()
