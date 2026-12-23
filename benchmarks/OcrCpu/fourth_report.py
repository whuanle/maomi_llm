"""Recompute fourth-round figures from local outputs. Exclude recognized text and labels."""
from collections import defaultdict
from statistics import median
from fourth import A,B,F,H,O,load
from fourth_http import S
from data.score import score
from archive_utils import records,select,sha
import json,csv,sys,math

def write(name,rows,output=O):
    with (output/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def pct(values,n):
    return sorted(values)[math.ceil(len(values)*n/100)-1]

def show(rows,fields):
    groups=defaultdict(list)
    for x in rows:
        groups[x["task"],x["workers"],x["engine"]].append(x)
    for key,group in groups.items():
        assert len(group)==3 or key[0]=="long"
        print(key,*(round(median(x[k] for x in group),3) for k in fields))

def read(path):
    return json.loads(path.read_bytes())

def inference(folder=F, output=O, old_engine="recfinal", new_engine="fourth",
              old_net="v4final-net", proof_dir="four-proof", borrowed=True):
    labels={k:load(A/f"data/{k}.jsonl","test") for k in ("lines","pages")}
    samples=[]
    runs=[]
    widths=defaultdict(list)
    matches=[]
    for p in sorted((A/folder).glob("*/summary.json")):
        s=read(p)
        label,w,r=p.parent.name.rsplit("-",2)
        task="rec-net" if label.startswith("rec-net") else label.split("-")[0]
        e=label[len(task)+1:]
        n=s["count"]
        rows=load(p.with_name("rows.jsonl"))
        truth=labels["pages" if task=="page" else "lines"]
        assert n==s["success"]==len(rows) and truth.keys()==rows.keys() and not s.get("remaining",0)
        assert all(not x["error"] for x in rows.values())
        assert s.get("reuseRgb",False)==(e=="borrowed")
        workers=int(w[1])
        info=dict(task=task,engine=e,workers=workers,round=int(r[1:]))
        times=[x["ms"] for x in rows.values()]
        net=task=="rec-net"
        base=load(A/folder/f"{task}-{old_net if net else old_engine}-{w}-{r}/rows.jsonl")
        assert list(rows)==list(base)
        if not net:
            if e not in ("ov","ort"):
                assert all(x[k]==base[i][k] for i,x in rows.items() for k in ("scores","boxes","confidence"))
            if task=="page":
                pairs=[(x,y) for i,v in rows.items() for x,y in zip(v["boxes"],base[i]["boxes"],strict=True)]
                assert len(pairs)==2953 and all(x[k]==y[k] for x,y in pairs for k in ("x","y","width","height","text","rawWidth"))
            else:
                pairs=[(x,base[i]) for i,x in rows.items()]
                assert len(pairs)==1000 and all(x["text"]==y["text"] and x["ids"]==y["ids"] for x,y in pairs)
            matches.append(dict(**info,count=len(pairs),
                scoreDelta=max(abs(x.get("score",0)-y.get("score",0)) for x,y in pairs),
                confidenceDelta=max(abs(x["confidence"]-y["confidence"]) for x,y in pairs)))
        if net and e in ("ov","ort"):
            metrics=dict(rate=s["throughput"],cpuMs=s["cpu_per_success_ms"],loadMs=s["load_with_import_ms"],
                firstMs=s["first_ms"],peakMiB=s["peak_rss"]/2**20,endMiB=s["end_rss"]/2**20,allocation="",wall=s["wall_ms"]/1000)
        else:
            metrics=dict(rate=s["rate"],cpuMs=s["cpuMs"]/n,loadMs=s["loadMs"],firstMs=s["firstMs"],
                peakMiB=s["peak"]/2**20,endMiB=s["working"]/2**20,allocation=s["allocation"]/n,wall=s["seconds"])
        runs.append(dict(**info,n=n,failed=0,p50=median(times),p95=pct(times,95),p99=pct(times,99),cores=s["cores"],
            budget=s.get("controlled",""),rgbBytes=s.get("rgbCapacityBytes",0),gc="/".join(map(str,s.get("gc",[]))),**metrics))
        for i,x in rows.items():
            lab=truth[i]
            samples.append(dict(**info,id=i,group=lab["group"],width=lab["width"],height=lab["height"],ms=x["ms"],
                boxes=len(x.get("boxes") or []),**select(x,"readMs decodeMs detMs cropMs recMs")))
            if task=="crop" and workers==4:widths[e,r,lab["group"]].append(x["ms"])
    assert (len(runs),len(matches),len(samples))==((45,33,31500) if borrowed else (42,30,31200))
    write("rounds.csv",runs,output)
    write("samples.csv",samples,output)
    write("width.csv",[dict(engine=e,round=int(r[1:]),group=g,n=len(v),mean=sum(v)/len(v),p50=median(v),p95=pct(v,95))
        for (e,r,g),v in sorted(widths.items())],output)
    quality=dict(comparisons=matches)
    for task,k,mode in [("crop","lines","line"),("page","pages","page")]:
        old,new=[load(A/folder/f"{task}-{engine}-w4t1b1-r0/rows.jsonl") for engine in (old_engine,new_engine)]
        result,_=score(labels[k],new,mode,old)
        quality[k]=select(result,"primary comparison")
    proof=A/proof_dir/f"rec-net-{new_engine}-net-w4t1b1-r0"
    with (B/"recognition/probabilities.csv").open() as f:hashes=list(csv.DictReader(f))
    ids=list(load(proof/"rows.jsonl"))
    assert len(hashes)==len(ids)==1000
    for i,row in enumerate(hashes):
        data=(proof/f"output/{i:06d}.bin").read_bytes()
        assert row["id"]==ids[i] and len(data)==1060000 and sha(data)==row["sha256"]
    quality["equalFp32Elements"]=265000000
    (output/"quality.json").write_text(json.dumps(quality,indent=2)+"\n",encoding="utf8")
    show(runs,("rate","cpuMs","p95","peakMiB","loadMs","firstMs"))
    print("page",[(r["engine"],round(r["allocation"]/1e6,3),r["gc"]) for r in runs if r["task"]=="page"])

def trials(groups=("point-try","point-check","stripe-try","stripe-check"),output=O):
    rows=[]
    for group in groups:
        for p in sorted((A/group).glob("*/summary.json")):
            s=read(p)
            assert s["count"]==s["success"] and not s["remaining"]
            rows.append(dict(task=group,engine=p.parent.name.split("-")[1],workers=s["workers"],
                round=int(p.parent.name[-1]),n=s["count"],split=s["split"],rate=s["rate"],cpuMs=s["cpuMs"]/s["count"]))
    if rows:
        write("trials.csv",rows,output)
        show(rows,("rate","cpuMs"))

def memory_windows(folder,engine,s):
    windows=[]
    data=read(folder/"memory.json")
    assert max(v[1] for v in data)==s["rss"]
    for start in range(0,math.ceil(s["wallSec"]),15):
        samples=[v[1]/2**20 for v in data if start<=v[0]<start+15]
        windows.append(dict(engine=engine,start=start,end=min(start+15,s["wallSec"]),n=len(samples),
            medianMiB=median(samples),peakMiB=max(samples),lastMiB=samples[-1]))
    return windows

def web(directory=S,folder=F,output=O,base="recfinal",budget=True):
    rounds=[]
    requests=[]
    windows=[]
    for p in sorted(directory.glob("*-c8-r*-x*/summary.json")):
        d=p.parent
        engine,_,r,count=d.name.split("-")
        cycles=int(count[1:])
        s=read(p)
        after=s["after"]
        assert after.get("reuseRgb",False)==(engine=="borrowed")
        assert not (after.get("rgbInUse",0) or after["queued"] or after["active"] or after["pixels"]["current"] or after["permits"]["current"])
        expected=load(A/folder/f"page-{base}-w4t1b1-{r}/rows.jsonl")
        total=0
        conf=det=0
        for item,i in zip(records(d/"requests.jsonl"),list(expected)*cycles,strict=True):
            assert item["id"]==i and item["status"]==200
            for a,b in zip(item["output"],expected[i]["boxes"],strict=True):
                assert a["text"]==b["text"] and all(a["box"][k]==b[k] for k in ("x","y","width","height"))
                det=max(det,abs(a["box"]["score"]-b["score"]))
                conf=max(conf,abs(a["confidence"]-b["confidence"]))
                total+=1
            requests.append(dict(run=d.name,**select(item,"seq id width height group uploadBytes bytes boxes status offsetMs ms queueMs decodeMs detectMs recognitionMs")))
        if engine not in ("ov","ort"):assert conf==det==0
        n=s["total"]
        assert n==s["success"]==cycles*100 and total==s["lines"]==cycles*2953
        rounds.append(dict(task="long" if cycles>1 else "http",workers=4,clients=8,engine=engine,round=int(r[1:]),n=n,failed=0,boxes=total,
            rate=n/s["wallSec"],wall=s["wallSec"],cpuMs=s["cpuSec"]*1000/n,cores=s["cpuSec"]/s["wallSec"],
            p50=s["ms"][0],p95=s["ms"][1],p99=s["ms"][2],queueP95=s["queueMs"][1],peakMiB=s["rss"]/2**20,
            endMiB=s["rssEnd"]/2**20,allocation=s["allocated"]/n,rgbBytes=after.get("rgbCapacityBytes",0),
            gen2=after["collections"][2]-s["before"]["collections"][2],scoreDelta=det,confidenceDelta=conf))
        if cycles>1:
            windows.extend(memory_windows(d,engine,s))
    assert sum(x["task"]=="http" for x in rounds)==15
    write("http.csv",rounds,output)
    write("requests.csv",requests,output)
    limited=H/"four-budget-x24"
    if budget and (limited/"summary.json").exists():
        s=read(limited/"summary.json")
        assert s["success"]==2400 and s["after"]["availableManagedBytes"]==512<<20
        windows.extend(memory_windows(limited,"limited",s))
    if windows:write("memory.csv",windows,output)
    show(rounds,("rate","p95","queueP95","cpuMs","peakMiB","endMiB","allocation","gen2"))

if __name__=="__main__":
    for arg in sys.argv[1:] or ("trials","inference","web"):
        {"web":web,"trials":trials,"inference":inference}[arg]()
