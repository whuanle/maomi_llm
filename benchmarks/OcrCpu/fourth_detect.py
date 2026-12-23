"""Production /v1/ocr/detect only, with SHA-pinned Tiny weights. Localhost."""
import json,os,sys,subprocess
from fourth import A,B,H,M,O

def serve(r,enabled,cycles=1,threads=4):
    d=H/"four-detect"/f"{'reuse' if enabled else 'default'}-t{threads}-r{r}-x{cycles}"
    env={**os.environ,"MAOMI_OCR_TINY_REUSE_RGB":str(int(enabled)),"MAOMI_OCR_TINY_SESSIONS":str(threads)}
    env.pop("DOTNET_ReadyToRun",None)
    if not (d/"disabled.json").exists():
        subprocess.run([sys.executable,B/"http/run.py","--mode","detect","--round",str(r),"--cycles",str(cycles),
            "--clients","8","--threads",str(threads),"--det",M/"det.onnx","--dll",H/"web4/Maomi.LLM.Web.dll","--out",d],
            check=True,env=env)
    s=json.loads((d/"summary.json").read_bytes())
    assert s["success"]==s["total"]==100*cycles and s["lines"]==2953*cycles
    assert json.loads((d/"disabled.json").read_bytes())["state"]=="local"
    return d

if __name__=="__main__":
    for cycles,threads,name in [(1,4,"detect"),(12,4,"detect-long"),(1,1,"detect-one")]:
        dirs=[]
        for r in range(3 if name=="detect" else 1):
            for enabled in ([False,True] if r!=1 else [True,False]):
                dirs.append(serve(r,enabled,cycles,threads))
        subprocess.run([sys.executable,B/"http/verify.py","--compare","--out",O/f"{name}.csv",*dirs],check=True)
