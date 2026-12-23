"""Recompute paired speed/quality and export only numeric metrics, hashes and sample IDs."""
from run import A, B
from data.score import load, score
from pathlib import Path
import csv, json, re, math, statistics as st
from collections import defaultdict

D=B/"specialized"
D.mkdir(exist_ok=True)
H=A/"http"
def write(name,rows):
    assert rows
    with (D/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def read(p):
    return json.loads(p.read_bytes())
def q(values,p):
    return sorted(values)[math.ceil(p*len(values)/100)-1]
def metrics():
    rounds=[]
    examples=[]
    labels={k:load(A/"data"/(k+".jsonl"),"test") for k in ("pages","lines","mobile","detection")}
    refs={}
    external=[]
    for folder in ("paired","single","parallel","aligned-test","receipts","phones","cross","system"):
        for p in sorted((A/folder).glob("*/summary.json")):
            d=p.parent
            m=re.fullmatch(r"(det-net|pixels|page|crop)-(cleanbase|dedicated|ov|ort|verified)-w(\d+)t(\d+)(?:b1)?-r(\d+)",d.name)
            if not m:continue
            task,e,w,t,r=m.groups()
            key={"receipts":"detection","phones":"mobile"}.get(folder,"lines" if task=="crop" else "pages")
            tag=labels[key]
            rows=load(d/"rows.jsonl")
            s=read(p)
            assert rows.keys()==tag.keys() and len(rows)==s["count"]==s["success"]
            assert not any(x["error"] for x in rows.values()) and s.get("remaining",0)==0
            times=[x["ms"] for x in rows.values()]
            n=len(rows)
            if task!="det-net" and e not in ("ov","ort"):
                ref=refs.setdefault((task,key),rows)
                for i,x in rows.items():
                    assert all(x[k]==ref[i][k] for k in ("boxes","text","ids","scores","confidence")), (p,i)
            if e in ("ov","ort") and task in ("page","pixels"):
                ref=refs[(task,key)]
                fields=("x","y","width","height","rawWidth","text")
                assert all(len(row["boxes"])==len(ref[i]["boxes"]) for i,row in rows.items())
                pairs=[(a,b) for i,x in rows.items() for a,b in zip(x["boxes"],ref[i]["boxes"])]
                assert all(a[k]==b[k] for a,b in pairs for k in fields), p
                external.append(dict(engine=e,task=task,round=r,matched=len(pairs),
                    maxScoreDelta=max(abs(a["score"]-b["score"]) for a,b in pairs),
                    maxConfidenceDelta=max(abs((a["confidence"] or 0)-(b["confidence"] or 0)) for a,b in pairs)))
            if e in ("ov","ort") and task=="det-net":
                info=dict(rate=s["throughput"],cpuMs=s["cpu_per_success_ms"],cores=s["cores"],
                    firstMs=s["first_ms"],loadMs=s["load_with_import_ms"],peakMiB=s["peak_rss"]/2**20,
                    residentMiB=s["end_rss"]/2**20,seconds=s["wall_ms"]/1000,alloc="",reserved="",remaining="",gc="")
            else:
                info=dict(rate=s["rate"],cpuMs=s["cpuMs"]/n,cores=s["cores"],
                    firstMs=s["firstMs"],loadMs=s["loadMs"],peakMiB=s["peak"]/2**20,
                    residentMiB=s["working"]/2**20,seconds=s["seconds"],alloc=s["allocation"]/n,
                    reserved=s.get("controlled",""),remaining=s.get("remaining",""),gc="/".join(map(str,s["gc"])))
            ident=dict(folder=folder,task=task,engine=e,workers=w,threads=t,round=r)
            rounds.append(dict(**ident,n=n,failed=0,boxes=sum(len(x.get("boxes") or []) for x in rows.values()),
                p50=st.median(times),p95=q(times,95),p99=q(times,99),**info))
            for i,x in rows.items():
                item=tag[i]
                examples.append(dict(**ident,id=i,group=item.get("group"),width=item["width"],height=item["height"],
                    ms=x["ms"],boxes=len(x.get("boxes") or []),**{k:x.get(k,"") for k in ("decodeMs","recMs","detMs","cropMs")}))
    write("rounds.csv",rounds)
    write("samples.csv",examples)
    agg=defaultdict(list)
    for x in rounds:
        agg[(x["folder"],x["task"],x["engine"],x["workers"])].append(x)
    for k,v in agg.items():
        print(k,len(v),*(round(st.median(x[c] for x in v),3) for c in ("rate","cpuMs","p95","loadMs","peakMiB")))
    quality={"external":external}
    for folder,task,key,mode in [("paired","crop","lines","line"),("paired","page","pages","page"),
            ("receipts","pixels","detection","det"),("phones","page","mobile","page")]:
        paths=[A/folder/f"{task}-{e}-w4t1b1-r0/rows.jsonl" for e in ("cleanbase","dedicated")]
        if not all(p.exists() for p in paths):continue
        old,new=(load(p) for p in paths)
        assert labels[key].keys()==new.keys()==old.keys()
        if key!="mobile":
            s,_=score(labels[key],new,mode,old)
            quality[key]=dict(primary=s["primary"],comparison=s["comparison"])
        else:quality[key]=dict(identical=len(new))
    if (A/"accuracy/identical.json").exists():
        quality["maps"]=read(A/"accuracy/identical.json")
        assert len(quality["maps"])==100
    (D/"quality.json").write_text(json.dumps(quality,indent=2),encoding="utf8")
    batches=[]
    for group in ("tiny","exclusive","adaptive","full"):
        current=group=="tiny" and (H/"paired-web/rounds.csv").exists()
        file=H/("paired-web" if current else group)/"rounds.csv"
        if not file.exists():continue
        for row in csv.DictReader(file.open()):
            # Use the new build's six-point adaptive sweep, and only the old
            # samples from the paired web rerun. Keep the historical prototype separate.
            if current and "-new-" in row["name"]:continue
            batches.append(dict(series=group,**row))
    for group in ("soak","long"):
        if (D/(group+".csv")).exists():
            with (D/(group+".csv")).open(encoding="utf8") as f:
                batches.extend(dict(series=group,**row) for row in csv.DictReader(f))
    if batches:write("http.csv",batches)

if __name__=="__main__":
    metrics()
