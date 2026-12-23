"""Cumulative overlay and data-only evidence. Keep earlier evidence immutable."""
from pathlib import Path
from zipfile import ZipFile
import csv,io,json
from archive_utils import overlay,archive,sha,records,select
from fifth import A,B,F,O,ACCEPT,H
from fifth_http import S
from fifth_report import groups

site=Path("../maomi-docs/docs/zh/maomi_runtime")
files=overlay(site,("specialized","v4","four","five"),42)
with ZipFile(A/"ocr-fourth-source.zip") as previous:
    assert not set(previous.namelist()).difference(files).difference({"assets.sha256","fourth-changes.csv"})
    diff=io.StringIO()
    writer=csv.writer(diff,lineterminator="\n")
    writer.writerow(["file","previousSha256","currentSha256"])
    for name,data in sorted(files.items()):
        old=sha(previous.read(name)) if name in previous.namelist() else ""
        if old!=sha(data):
            writer.writerow([name,old,sha(data)])
files["fifth-changes.csv"]=diff.getvalue().encode()
items={n:b for n,b in files.items() if n in ("BASE.txt","fifth-changes.csv") or
    n.startswith("maomi_llm/benchmarks/OcrCpu/fifth") or n.endswith(("/point_trials.py","/archive_utils.py",
    "/fourth.py","/fourth_report.py","/fourth_http.py","/fourth_widths.py","/fourth_charts.py",
    "/recognition_trials.py","/recognition/probabilities.csv"))}

def add(p,value=None):
    items["raw/"+p.relative_to(A).as_posix()]=p.read_bytes() if value is None else json.dumps(value,indent=2).encode()

for name in ("f5-gated.asm","f5-addr.asm"):
    add(A/name)
for name in (*groups,F,"five-proof","five-edge",ACCEPT,"addr-proof","addr-edge"):
    paths=sorted((A/name).glob("*/summary.json"))
    assert paths,name
    for p in paths:
        add(p)
        info=json.loads(p.with_name("command.json").read_bytes())
        add(p.with_name("runtime.json"),select(info,"env cpus"))
paths=sorted(S.glob("*/summary.json"))+sorted((H/ACCEPT).glob("*/summary.json"))
assert len(paths)==30
for p in paths:
    add(p)
    add(p.with_name("memory.json"))
    info=json.loads(p.with_name("config.json").read_bytes())
    add(p.with_name("runtime.json"),select(info,"cpus caller weights assemblies tieredCompilation readyToRun manifest seed"))
for folder in (H/"five-long/fifth-c8-r0-x24",H/"five-long/f5addr-c8-r0-x24"):
    for file in ["summary.json","memory.json"]:add(folder/file)
    config=json.loads((folder/"config.json").read_bytes())
    add(folder/"runtime.json",select(config,"cpus caller weights assemblies tieredCompilation readyToRun manifest seed"))
    timings=[select(row,"seq id sha256 width height group uploadBytes bytes boxes status offsetMs ms queueMs decodeMs detectMs recognitionMs")
             for row in records(folder/"requests.jsonl")]
    assert len(timings)==2400 and all(r["status"]==200 for r in timings)
    add(folder/"timing.json",timings)
for engine in ("f5profile","f5finalp","f5addrp"):
    paths=list((A/engine).glob("*-r*/rec.tsv"))
    assert len(paths)==(12 if engine=="f5profile" else 6)
    for p in paths:add(p)
for V in (A/"validation/fifth",A/"validation/fifthfinal"):
    for n in ("build.json","packages.json","consumers.csv"):add(V/n)
    report=json.loads((V/"summary.json").read_bytes())
    report["tests"]["test-Ocr.PublicConsumer-0"]="passed"
    assert report["built"]==120 and report["packed"]==15 and len(report["tests"])>=10
    add(V/"summary.json",report)
    checks=[select(x,"label returncode seconds") for x in records(V/"commands.jsonl")]
    assert all(any(y["label"]==label and not y["returncode"] for y in checks)
               for label in ("isolated-test-v4-net11.0","isolated-test-v6-net11.0","aot-test-v4","aot-test-v6"))
    add(V/"commands.json",checks)
for name,data in items.items():
    if name.endswith((".csv",".json")):
        assert not any(key in data.lower() for key in (b'"text":',b'"output":',b'"prediction":',b'"authorization":')),name
archive(A/"ocr-fifth-source.zip",files)
archive(A/"ocr-fifth-evidence.zip",items)
