"""Optional managed heap budget, independent from the like-for-like version and framework tests."""
import os,sys,subprocess,csv,json
from fourth import A,B,M,H,O
from fourth_http import S

def check(cycles):
    d=H/f"four-budget-x{cycles}"
    cap=512<<20
    if not (d/"summary.json").is_file():
        subprocess.run([sys.executable,B/"http/run.py","--mode","v4","--threads","1","--clients","8",
            "--cycles",str(cycles),"--det",M/"det.onnx","--v4",M/"v4.gguf","--dll",H/"budget4/OcrHttp.dll","--out",d],
            env={**os.environ,"DOTNET_ReadyToRun":"0","OCR_REUSE_RGB":"1","DOTNET_GCHeapHardLimit":format(cap,"X")},check=True)
    summary=json.loads((d/"summary.json").read_bytes())
    after=summary["after"]
    assert summary["total"]==summary["success"]==100*cycles
    assert after["availableManagedBytes"]==cap and after["reuseRgb"] and not after["rgbInUse"]
    assert not (after["queued"] or after["active"] or after["permits"]["current"] or after["pixels"]["current"])
    output=O/("budget.csv" if cycles>1 else "budget-smoke.csv")
    subprocess.run([sys.executable,B/"http/verify.py","--compare","--serial",A/"four-accept/page-recfinal-w4t1b1-r0/rows.jsonl",
        "--out",output,S/f"borrowed-c8-r0-x{cycles}",d],check=True)
    print("confirmed managed heap budget",cap,"gen2",after["collections"][2]-summary["before"]["collections"][2])
    print(output.read_text(encoding="utf8"))

if __name__=="__main__":
    for n in (1,24):check(n)
