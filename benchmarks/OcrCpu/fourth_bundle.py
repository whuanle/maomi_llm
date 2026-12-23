"""Build the cumulative overlay, isolated fourth-round change list and numeric archive."""
from pathlib import Path
from zipfile import ZipFile
import csv,io,json
from archive_utils import overlay,archive,sha,records,select
from run import A,B

V=A/"validation/fourth"
site=Path("../maomi-docs/docs/zh/maomi_runtime")
files=overlay(site,("specialized","v4","four"),31)
with ZipFile(A/"ocr-recognition-source.zip") as previous:
    assert not set(previous.namelist()).difference(files).difference({"assets.sha256"})
    diff=io.StringIO()
    writer=csv.writer(diff,lineterminator="\n")
    writer.writerow(["file","previousSha256","currentSha256"])
    for name,data in sorted(files.items()):
        old=sha(previous.read(name)) if name in previous.namelist() else ""
        if old!=sha(data):
            writer.writerow([name,old,sha(data)])
files["fourth-changes.csv"]=diff.getvalue().encode()
items={n:b for n,b in files.items() if n in ("BASE.txt","fourth-changes.csv") or
    n.startswith("maomi_llm/benchmarks/OcrCpu/fourth") or n.endswith(("/point_trials.py","/archive_utils.py","/recognition/probabilities.csv"))}

def add(p):
    items["raw/"+p.relative_to(A).as_posix()]=p.read_bytes()
def filtered(p,value):
    items["raw/"+p.relative_to(A).as_posix()]=json.dumps(value,indent=2).encode()

for n in ("build.json","packages.json","consumers.csv"):
    add(V/n)
report=json.loads((V/"summary.json").read_bytes())
report["tests"]["test-Ocr.PublicConsumer-0"]="passed"
assert report["built"]==120 and report["packed"]==15 and len(report["tests"])>=10
filtered(V/"summary.json",report)
checks=[select(x,"label returncode seconds") for x in records(V/"commands.jsonl")]
assert all(any(y["label"]==label and not y["returncode"] for y in checks)
           for label in ("isolated-test-v4-net11.0","isolated-test-v6-net11.0","aot-test-v4","aot-test-v6"))
filtered(V/"commands.json",checks)
for name in ("point-try","point-check","stripe-try","stripe-check","four-accept","four-proof","four-edge"):
    for p in (A/name).glob("*/summary.json"):
        add(p)
        info=json.loads(p.with_name("command.json").read_bytes())
        filtered(p.with_name("runtime.json"),select(info,"env cpus"))
for group,count in (("four-accept",17),("four-detect",10)):
    dirs=sorted((A/"http"/group).glob("*/summary.json"))
    assert len(dirs)==count,(group,len(dirs))
    for p in dirs:
        add(p.with_name("memory.json"))
        info=json.loads(p.with_name("config.json").read_bytes())
        filtered(p.with_name("runtime.json"),select(info,"cpus caller weights assemblies tieredCompilation readyToRun manifest seed"))
        if group=="four-accept":
            add(p)
        else:
            # Strip service status and never include local model paths or request bodies.
            s=json.loads(p.read_bytes())
            filtered(p,select(s,"total success count wallSec cpuSec cpuMs throughput lines rss rssEnd ms queueMs readySec firstMs"))
            timing=[select(row,"seq id sha256 width height group uploadBytes bytes boxes status offsetMs ms queueMs")
                    for row in records(p.with_name("requests.jsonl"))]
            assert len(timing)==s["success"]==s["total"] and all(x["status"]==200 for x in timing)
            filtered(p.with_name("timing.json"),timing)
for cycles in (1,24):
    for file in ("summary.json","memory.json"):
        add(A/f"http/four-budget-x{cycles}"/file)
    folder=A/f"http/four-budget-x{cycles}"
    timing=[select(row,"seq id width height group uploadBytes bytes boxes status offsetMs ms queueMs decodeMs detectMs recognitionMs")
            for row in records(folder/"requests.jsonl")]
    assert len(timing)==100*cycles and all(row["status"]==200 for row in timing)
    filtered(folder/"timing.json",timing)
    config=json.loads((folder/"config.json").read_bytes())
    filtered(folder/"runtime.json",select(config,"cpus caller weights assemblies tieredCompilation readyToRun manifest seed"))
for name,data in items.items():
    if name.endswith((".csv",".json")):
        assert not any(key in data.lower() for key in (b'"text":',b'"output":',b'"prediction":',b'"authorization":')),name
archive(A/"ocr-fourth-source.zip",files)
archive(A/"ocr-fourth-evidence.zip",items)
