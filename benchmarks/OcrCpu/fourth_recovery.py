"""Standalone correctness checks. Don't include these requests in throughput figures."""
import subprocess,sys,json,os
from fourth import A,B,H,M,O,load

def check():
    data=A/"data/pages.jsonl"
    images=[data.parent/x["path"] for x in load(data,"test").values()]
    assert len(images)==100
    subprocess.run(["dotnet","run","-c","Release","--project","tests/Maomi.LLM.Ocr.QuickStart.Tests",
        "-p:NuGetAudit=false","--","load-into",*images],check=True)
    d=H/"four-recovery"
    if not (d/"recovery.json").is_file():
        subprocess.run([sys.executable,B/"http/run.py","--mode","v4","--threads","1",
            "--clients","8","--overload","--det",M/"det.onnx","--v4",M/"v4.gguf",
            "--dll",H/"fourth/OcrHttp.dll","--out",d],env={**os.environ,"DOTNET_ReadyToRun":"0","OCR_REUSE_RGB":"1"},check=True)
    result=json.loads((d/"recovery.json").read_bytes())
    state=result["cancel"]
    assert all(state[k]>0 for k in ("cancelled","rejected","timedOut"))
    assert state["reuseRgb"] and state["rgbInUse"]==state["queued"]==state["active"]==0
    assert state["pixels"]["current"]==state["permits"]["current"]==0
    assert result["recovered"]["status"]==200
    assert result["recovered"]["output"]==json.loads((d/"warm.json").read_bytes())[0]["output"]
    info={"files":len(images),"status":200,**{k:state[k] for k in
        ("cancelled","rejected","timedOut","rgbInUse","rgbCapacityBytes","active","queued")}}
    (O/"recovery.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":check()
