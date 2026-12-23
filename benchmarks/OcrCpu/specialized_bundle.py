"""Archive only reviewed OCR source paths and numeric experiment evidence. Run in the dedicated tree."""
from pathlib import Path
from archive_utils import git, reviewed, archive, records, select
import csv, json, re
from run import A, B

D=B/"specialized"
V=A/"validation/dedicated"
site=Path("../maomi-docs/docs/zh/maomi_runtime")
base=git("rev-parse","ad246ee").decode().strip()
assert git("rev-parse","HEAD").decode().strip()==base
changed=[Path(p) for p in git("ls-files","-mo","--exclude-standard","-z").decode().split("\0") if p]
files={}
for p in changed:
    assert reviewed(p) and p.suffix in (".md",".cs",".csproj",".slnx",".py",".csv",".json"),p
    files["maomi_llm/"+p.as_posix()]=p.read_bytes()
for p in [site/"04-ocr.md",*site.glob("images/ocr-specialized-*.svg"),*site.glob("data/ocr-specialized-*.csv"),site/"data/ocr-specialized-quality.json"]:
    files["maomi-docs/docs/zh/maomi_runtime/"+p.relative_to(site).as_posix()]=p.read_bytes()
files["BASE.txt"]=("Overlay maomi_llm/ on "+base+" and maomi-docs/docs/ on d0fb092.\n").encode()
archive(A/"ocr-specialized-source.zip",files)

items={"BASE.txt":files["BASE.txt"]}
for name,data in files.items():
    if name.startswith(("maomi_llm/benchmarks/","maomi-docs/")):
        items[name]=data
def add(p):
    items["raw/"+p.relative_to(A).as_posix()]=p.read_bytes()
for p in [A/"tile24.asm",A/"accuracy/identical.json",V/"build.json",V/"packages.json",V/"consumers.csv"]:
    add(p)
summary=json.loads((V/"summary.json").read_bytes())
summary["tests"]={k:("passed" if k=="test-Ocr.PublicConsumer-0" else v) for k,v in summary["tests"].items()}
items["raw/validation/summary.json"]=json.dumps(summary,indent=2).encode()
checks=[select(x,"label returncode seconds") for x in records(V/"commands.jsonl")]
assert all(x["returncode"]==0 for x in checks)
items["raw/validation/commands.json"]=json.dumps(checks,indent=2).encode()
for p in [*A.glob("site-check*.log"),A/"site-offline.log",A/"site.log"]:
    lines=p.read_text(encoding="utf8",errors="replace").splitlines()
    items["raw/validation/"+p.name]="\n".join(s for s in lines if re.search(r"tests 37|pass 3|fail [01]|304 !== 200|runtime.test.ts:234",s) and "workspace" not in s).encode()
for n in ("gate1","stem2","spatial3","repeat4","point5","depth6","input7"):
    for f in ("det.tsv","detstage.tsv"):add(A/n/f)
for f in ("det.tsv","detstage.tsv"):
    items["raw/diag-final/"+f]=(Path("../maomi_llm_ocr_cpu")/A/"diag-final"/f).read_bytes()
for n in ("paired","single","system","parallel","aligned-test","cross","phones","receipts","reuse-tune","accuracy","proof","recheck"):
    for p in (A/n).glob("*/summary.json"):
        add(p)
        config=json.loads(p.with_name("command.json").read_bytes())
        items["raw/"+p.with_name("runtime.json").relative_to(A).as_posix()]=json.dumps(select(config,"env cpus"),indent=2).encode()
with (D/"http.csv").open(encoding="utf8") as f:
    for row in csv.DictReader(f):
        s=row["series"]
        d=A/"http"/(s if s not in ("long","soak") else "")/row["name"]
        for name in ("memory.json","summary.json","disabled.json"):
            if (d/name).is_file():add(d/name)
        safe=[select(x,"seq id sha256 width height group model uploadBytes bytes boxes status offsetMs ms queueMs decodeMs detectMs recognitionMs")
              for x in records(d/"requests.jsonl")]
        assert len(safe)==int(row["requests"])==int(row["success"])
        items["raw/"+d.relative_to(A).as_posix()+"/timings.jsonl"]="".join(json.dumps(x)+"\n" for x in safe).encode()
archive(A/"ocr-specialized-evidence.zip",items)
