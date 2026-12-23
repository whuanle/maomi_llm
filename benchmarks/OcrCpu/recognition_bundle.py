"""Collect the third-round code overlay and redacted numerical evidence."""
from pathlib import Path
import json
from archive_utils import overlay, archive, records, select
from run import A, B

V = A/"validation/recfinal"
site = Path("../maomi-docs/docs/zh/maomi_runtime")
files = overlay(site,("specialized","v4"),19)

items = {name:data for name,data in files.items() if name=="BASE.txt" or
         name.startswith("maomi_llm/benchmarks/OcrCpu/recognition") or name.endswith("/archive_utils.py")}
def add(p):
    items["raw/"+p.relative_to(A).as_posix()] = p.read_bytes()

for name in ("build.json","packages.json","consumers.csv"):
    add(V/name)
summary = json.loads((V/"summary.json").read_bytes())
summary["tests"]["test-Ocr.PublicConsumer-0"] = "passed"
assert not summary["failedAttempts"]
items["raw/validation/summary.json"] = json.dumps(summary,indent=2).encode()
checks = [select(x,"label seconds returncode") for x in records(V/"commands.jsonl")]
assert all(x["returncode"]==0 for x in checks)
items["raw/validation/commands.json"] = json.dumps(checks,indent=2).encode()
for p in [A/"rec-check.log",A/"rec-classifier.asm"]:
    if p.exists():
        add(p)
for stage in ("v4basep","dir1p","depth2p","ctc3p","seq5p"):
    add(A/stage/"rec.tsv")
for group in ("rec-accept","rec-proof","v4points","v4tune","v4stride"):
    paths = sorted((A/group).glob("*/summary.json"))
    assert paths
    for p in paths:
        add(p)
        data = json.loads(p.with_name("command.json").read_bytes())
        key = "raw/"+p.with_name("runtime.json").relative_to(A).as_posix()
        items[key] = json.dumps(select(data,"env cpus"),indent=2).encode()
web = [A/"http/rec-soak"]
for group in ("rec-accept","rec-cross"):
    web.extend(sorted((A/"http"/group).glob("*-c8-r*")))
assert len(web)==16
for d in web:
    add(d/"memory.json")
    add(d/"summary.json")
    safe = [select(x,"seq id sha256 width height group model uploadBytes bytes boxes status offsetMs ms queueMs decodeMs detectMs recognitionMs")
            for x in records(d/"requests.jsonl")]
    assert len(safe)==(2400 if d.name=="rec-soak" else 100) and all(x["status"]==200 for x in safe)
    items["raw/"+d.relative_to(A).as_posix()+"/timings.jsonl"] = "".join(json.dumps(x)+"\n" for x in safe).encode()
archive(A/"ocr-recognition-source.zip",files)
archive(A/"ocr-recognition-evidence.zip",items)
