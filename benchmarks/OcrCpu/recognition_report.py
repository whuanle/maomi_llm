"""Rebuild the v4 acceptance report without including images or decoded text."""
from collections import defaultdict
from statistics import median
from pathlib import Path
from data.score import load, score
from run import A,B
from recognition import F,H
import math,csv,json,shutil,sys

OUT=B/"recognition"
OUT.mkdir(exist_ok=True)
def read(p):
    return json.loads(p.read_bytes())

def write(name,items):
    with (OUT/name).open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)

def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]

def stages():
    # Inclusive fused time is attributed to the first executed graph node.
    regions=dict(first=range(9,17),middle=range(57,65),depth=[97,113,129,145,161,183,205,221],
        pool=[237],sequence=[238,353],classifier=[900],point=[89,105,121,137,153,175,197,213,229])
    result=[]
    for stage in ["v4basep","dir1p","depth2p","ctc3p","seq5p"]:
        ops={}
        for line in (A/stage/"rec.tsv").read_text().splitlines():
            i,name,count,ms=line.split("\t")
            assert int(count)==328
            ops[int(i)]=float(ms)
        result.append(dict(stage=stage,lines=328,**{key:round(sum(ops.get(i,0) for i in ids),5) for key,ids in regions.items()}))
    write("stages.csv",result)
    rows=[]
    for folder in ("v4tune","v4points","v4stride"):
        for p in sorted((A/folder).glob("*/summary.json")):
            s=read(p)
            assert s["count"]==s["success"] and s["remaining"]==0
            rows.append(dict(folder=folder,run=p.parent.name,split=s["split"],lines=s["count"],workers=s["workers"],
                rate=s["rate"],cpuMs=s["cpuMs"]/s["count"],loadMs=s["loadMs"],peakMiB=s["peak"]/2**20))
    if rows:
        write("trials.csv",rows)

def sustained():
    folder=H/"rec-soak"
    totals=read(folder/"summary.json")
    assert totals["total"]==totals["success"]==2400 and totals["lines"]==70872
    state=totals["after"]
    assert not (state["active"] or state["queued"] or state["pixels"]["current"] or state["permits"]["current"])
    memory=read(folder/"memory.json")
    assert max(x[1] for x in memory)==totals["rss"] and memory[-1][1]==totals["rssEnd"]
    rows=[]
    for start in range(0,math.ceil(totals["wallSec"]),30):
        data=[x[1]/2**20 for x in memory if start<=x[0]<start+30]
        rows.append(dict(start=start,end=min(start+30,totals["wallSec"]),samples=len(data),
            medianMiB=median(data),peakMiB=max(data),lastMiB=data[-1]))
    write("memory.csv",rows)

def acceptance(check):
    data={k:load(A/f"data/{k}.jsonl","test") for k in ("lines","pages")}
    rounds=[]
    examples=[]
    quality=[]
    bygroup=defaultdict(list)
    traces=defaultdict(list)
    for path in sorted((A/F).glob("*/summary.json")):
        tag,shape,r=path.parent.name.rsplit("-",2)
        task="rec-net" if tag.startswith("rec-net-") else tag.split("-")[0]
        e=tag[len(task)+1:]
        w=int(shape[1])
        rows=load(path.with_name("rows.jsonl"))
        s=read(path)
        n=s["count"]
        labels=data["pages" if task=="page" else "lines"]
        assert labels.keys()==rows.keys() and n==len(rows)==s["success"] and not s.get("remaining",0)
        assert all(not row["error"] for row in rows.values())
        if task!="rec-net":
            baseline=load(A/F/f"{task}-verified-w4t1b1-{r}/rows.jsonl")
            assert list(rows)==list(baseline)
            external=e in ("ov","ort")
            if not external:
                assert all(all(x[k]==baseline[i][k] for k in ("text","confidence","ids","scores","boxes")) for i,x in rows.items())
            if task=="page":
                pairs=[(a,b) for i,x in rows.items() for a,b in zip(x["boxes"],baseline[i]["boxes"],strict=True)]
                assert len(pairs)==2953 and all(a[k]==b[k] for a,b in pairs for k in ("x","y","width","height","rawWidth","text"))
            else:
                pairs=[(x,baseline[i]) for i,x in rows.items()]
                assert len(pairs)==1000 and all(a["text"]==b["text"] and a["ids"]==b["ids"] for a,b in pairs)
            quality.append(dict(run=path.parent.name,matched=len(pairs),
                scoreDelta=max(abs(a.get("score",0)-b.get("score",0)) for a,b in pairs),
                confidenceDelta=max(abs(a["confidence"]-b["confidence"]) for a,b in pairs)))
        info=dict(task=task,engine=e,workers=w,round=int(r[1:]))
        times=[x["ms"] for x in rows.values()]
        if task=="rec-net" and e in ("ort","ov"):
            record=dict(rate=s["throughput"],cpuMs=s["cpu_per_success_ms"],loadMs=s["load_with_import_ms"],
                firstMs=s["first_ms"],peakMiB=s["peak_rss"]/2**20,endMiB=s["end_rss"]/2**20,allocation="",budget="",gc="",wall=s["wall_ms"]/1000)
        else:
            record=dict(rate=s["rate"],cpuMs=s["cpuMs"]/n,loadMs=s["loadMs"],firstMs=s["firstMs"],
                peakMiB=s["peak"]/2**20,endMiB=s["working"]/2**20,allocation=s["allocation"]/n,budget=s.get("controlled",""),
                gc="/".join(map(str,s["gc"])),wall=s["seconds"])
        row=dict(**info,count=n,failed=0,p50=median(times),p95=p95(times),p99=sorted(times)[math.ceil(n*.99)-1],
            cores=s["cores"],**record)
        rounds.append(row)
        traces[(task,w,e)].append(row)
        for i,x in rows.items():
            lab=labels[i]
            examples.append(dict(**info,id=i,width=lab["width"],height=lab["height"],group=lab["group"],ms=x["ms"],
                boxes=len(x.get("boxes") or []),**{k:x.get(k,"") for k in ("readMs","decodeMs","recMs","cropMs","detMs")}))
            if task=="crop" and w==4:bygroup[e,lab["group"],r].append(x["ms"])
    if check:
        assert len(traces)==14 and all(len(x)==3 for x in traces.values())
        assert len(quality)==30
    for k,v in traces.items():
        print(k,len(v),*(round(median(x[f] for x in v),3) for f in ("rate","cpuMs","p95","peakMiB","loadMs","firstMs")))
    write("rounds.csv",rounds)
    write("samples.csv",examples)
    write("width.csv",[dict(engine=e,group=g,round=int(r[1:]),n=len(values),mean=sum(values)/len(values),
        p50=median(values),p95=p95(values)) for (e,g,r),values in sorted(bygroup.items())])
    checks=dict(comparisons=quality)
    for task,k,mode in [("crop","lines","line"),("page","pages","page")]:
        old,new=[load(A/F/f"{task}-{e}-w4t1b1-r0/rows.jsonl") for e in ("verified","recfinal")]
        stats,_=score(data[k],new,mode,old)
        checks[k]={key:stats[key] for key in ("primary","comparison")}
    if check:
        hashes=read(A/"rec-proof/probabilities.json")
        assert len(hashes)==1000
        checks["fp32Elements"]=len(hashes)*40*6625
        write("probabilities.csv",hashes)
        source=H/F/"rounds.csv"
        with source.open() as f:http=list(csv.DictReader(f))
        assert len(http)==6 and all(x["requests"]==x["success"]=="100" and x["checkedBoxes"]==x["checkedLines"]=="2953" for x in http)
        shutil.copyfile(source,OUT/"http.csv")
        for engine in ("old","new"):
            group=[x for x in http if f"-{engine}-" in x["name"]]
            print("HTTP",engine,*(round(median(float(x[k]) for x in group),3) for k in ("rate","ms95","cpuMs","peakMiB")))
        cross=[]
        ref=load(A/F/"page-verified-w4t1b1-r0/rows.jsonl")
        for p in sorted((H/"rec-cross").glob("*-c8-r*/summary.json")):
            d=p.parent
            s=read(p)
            rows=load(d/"requests.jsonl")
            engine,_,r=d.name.split("-")
            expected=load(A/F/f"page-verified-w4t1b1-{r}/rows.jsonl")
            assert list(rows)==list(expected) and len(rows)==s["success"]==s["total"]==100
            pairs=[(a,b) for i,x in rows.items() for a,b in zip(x["output"],ref[i]["boxes"],strict=True)]
            assert len(pairs)==2953 and all(x["status"]==200 for x in rows.values())
            assert all(a["text"]==b["text"] and all(a["box"][k]==b[k] for k in ("x","y","width","height")) for a,b in pairs)
            cross.append(dict(engine=engine,round=int(r[1:]),count=100,boxes=len(pairs),rate=100/s["wallSec"],
                cpuMs=s["cpuSec"]*10,wall=s["wallSec"],p50=s["ms"][0],p95=s["ms"][1],p99=s["ms"][2],
                queueP95=s["queueMs"][1],peakMiB=s["rss"]/2**20,endMiB=s["rssEnd"]/2**20,
                scoreDelta=max(abs(a["box"]["score"]-b["score"]) for a,b in pairs),
                confidenceDelta=max(abs(a["confidence"]-b["confidence"]) for a,b in pairs)))
        assert len(cross)==9
        write("cross-http.csv",cross)
        for e in ("recfinal","ov","ort"):
            print("cross",e,*(round(median(x[k] for x in cross if x["engine"]==e),3) for k in ("rate","p95","cpuMs","peakMiB")))
    (OUT/"quality.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    if all((A/name/"rec.tsv").exists() for name in ("v4basep","dir1p","depth2p","ctc3p","seq5p")):
        stages()
    acceptance("--partial" not in sys.argv)
    if (H/"rec-soak/summary.json").exists():
        sustained()
