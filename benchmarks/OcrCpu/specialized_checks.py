"""Verify the final rebuild and export per-node tuning measurements from archived traces."""
from run import A, B, run
from specialized_report import D, read, write
from data.score import load
import hashlib, json, sys

def proof():
    run("proof","det-net","verified",4,split="test",dump=True,minimum=True)
    run("proof","page","verified",4,split="test",minimum=True)
    for i in range(3):
        run("recheck","det-net","verified",4,split="test",minimum=True,r=i)
    hashes=read(A/"accuracy/identical.json")
    assert len(hashes)==100
    for h in hashes:
        raw=(A/"proof/det-net-verified-w4t1b1-r0/output"/h["file"]).read_bytes()
        assert len(raw)==640*640*4 and hashlib.sha256(raw).hexdigest()==h["sha256"]
    old=load(A/"paired/page-cleanbase-w4t1b1-r0/rows.jsonl")
    new=load(A/"proof/page-verified-w4t1b1-r0/rows.jsonl")
    assert len(old)==100 and old.keys()==new.keys()
    assert all(not new[i]["error"] and new[i]["boxes"]==old[i]["boxes"] for i in old)
    count=sum(len(row["boxes"]) for row in new.values())
    assert count==2953
    info={"maps":len(hashes),"matchedFp32":len(hashes)*640*640,"pages":len(old),"boxes":count,
          "detPerSecond":[read(A/f"recheck/det-net-verified-w4t1b1-r{i}/summary.json")["rate"] for i in range(3)]}
    print(info)
    (D/"rebuild.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")

def trials():
    rows=[]
    for name in ("diag-final","gate1","stem2","spatial3","repeat4","point5","depth6","input7"):
        p=A/name
        if name=="diag-final" and not p.exists():
            p="../maomi_llm_ocr_cpu"/p
        def measurements(file):
            return {int(i):float(ms)/int(count) for i,op,count,ms in
                    (line.split("\t") for line in (p/file).read_text().splitlines())}
        ops=measurements("det.tsv")
        def total(indices):
            return round(sum(ops.get(i,0) for i in indices),5)
        gates=(19,28,37,51,60,69,83,92,107,116,125,139,148)
        row=dict(stage=name,network=measurements("detstage.tsv")[2],input=ops[0],stem=total(range(2,8)),
            spatial8=total([8,9]),gates=total(i+j for i in gates for j in range(7)),
            points=total([10,11,172,180,213,222]),depth=total([212,221]),head=total([234,235]),up=total(range(236,241)))
        print(row)
        rows.append(row)
    write("trials.csv",rows)

if __name__=="__main__":
    for name in sys.argv[1:]:
        {"proof":proof,"trials":trials}[name]()
