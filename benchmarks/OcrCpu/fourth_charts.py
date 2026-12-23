"""Regenerate the fourth-round article from the audited tables only."""
import csv,sys,shutil,math
from pathlib import Path
from statistics import median
from html import escape
from xml.etree import ElementTree as ET
from fourth import O

base=Path(sys.argv[1] if len(sys.argv)>1 else "../maomi-docs/docs/zh/maomi_runtime")
def rows(file):
    with (O/file).open(encoding="utf8") as f:return list(csv.DictReader(f))

def med(table,field,**where):
    values=[float(r[field]) for r in table if all(r[k]==v for k,v in where.items())]
    assert len(values)==3
    return median(values)

ink,gray,green,blue,amber="#153249","#63738b","#007568","#285aac","#b45309"
def text(x,y,v,size=16,c=ink,align="start",bold=False):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{align}" font-size="{size}" font-weight="{650 if bold else 400}" fill="{c}">{escape(str(v))}</text>'
def bar(x,y,w,c):
    return f'<rect x="{x}" y="{y}" width="{w:.1f}" height="20" rx="4" fill="{c}"/>'
def save(name,title,sub,body,h,prefix='four'):
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title caption" viewBox="0 0 960 {h}">'
        f'<title id="title">{title}</title><desc id="caption">{sub}</desc><rect width="960" height="{h}" rx="16" fill="#f5f8fc"/>'
        '<g font-family="Segoe UI,Microsoft YaHei,sans-serif">'+text(32,42,title,24,bold=True)+text(32,74,sub,16,"#425870")+body+"</g></svg>")
    ET.fromstring(svg)
    (base/"images"/f"ocr-{prefix}-{name}.svg").write_text(svg,encoding="utf8")

def columns(names,groups):
    body=""
    for j,(label,values) in enumerate(groups):
        x=188+j*256
        body+=text(x,121,label,16,bold=True)
        for i,((desc,c),value) in enumerate(zip(names,values,strict=True)):
            y=143+i*44
            w=168*value/max(values)
            if not j:body+=text(30,y+16,desc,16,c,bold=True)
            body+=bar(x,y,w,c)+text(x+w+8,y+16,f"{value:.2f}",16,c,bold=True)
    return body

def throughput():
    data=rows("rounds.csv")
    names=[("第三轮",gray),("第四轮",green),("OpenVINO",amber),("ONNX Runtime",blue)]
    metrics=[]
    for task,label in [("rec-net","完整概率 · 行/秒"),("crop","裁剪到文字 · 行/秒"),("page","整页文件 · 页/秒")]:
        engines=["v4final-net","fourth-net"] if task=="rec-net" else ["recfinal","fourth"]
        metrics.append((label,[med(data,"rate",engine=e,task=task,workers="4") for e in engines+["ov","ort"]]))
    save("rate","四核 OCR 吞吐量","1,000 行和 100 页，交替执行三轮   ·   默认解码   ·   每列独立刻度，越高越好",columns(names,metrics),327)
    table=rows("width.csv")
    body=""
    for k,(e,label,c) in enumerate([("recfinal","第三轮",gray),("fourth","第四轮",green)]):
        x=330+175*k
        body+=bar(x,98,26,c)+text(x+35,114,label,16,c,bold=True)
    for i,(g,label) in enumerate(zip(["w96","w192","w320","w640","w640plus"],["≤96","97–192","193–320","321–640",">640"])):
        x=134+174*i
        for j,(e,c) in enumerate([("recfinal",gray),("fourth",green)]):
            value=med(table,"mean",group=g,engine=e)
            h=value*16
            xx=x-63+j*68
            body+=f'<rect x="{xx}" y="{351-h:.1f}" width="58" height="{h:.1f}" rx="4" fill="{c}"/>'
            body+=text(xx+29,340-h,f"{value:.2f}",16,c,"middle",True)
        n=next(row["n"] for row in table if row["group"]==g)
        body+=text(x,380,label,16,ink,"middle")+text(x,404,f"{n} 行",14,gray,"middle")
    save("width","短行节约的时间更多","按等比缩放到高 48 像素后的宽度分组   ·   每组每行平均毫秒数，越低越好",body,427)

def web():
    data=rows("http.csv")
    names=[("第三轮",gray),("第四轮",green),("复用 RGB",blue),("OpenVINO",amber),("ONNX Runtime","#6c589e")]
    metrics=[(label,[med(data,field,engine=e,task="http") for e in ["recfinal","fourth","borrowed","ov","ort"]])
             for field,label in [("rate","吞吐 · 页/秒"),("p95","客户端 P95 · 毫秒"),("peakMiB","工作集峰值 · MiB")]]
    save("web","8 路并发整页 HTTP","同一实验宿主，含传输和排队   ·   复用 RGB 为第四轮可选配置   ·   每列独立刻度",columns(names,metrics),370)
    data=rows("memory.csv")
    body=""
    xmax=math.ceil(max(float(r["end"]) for r in data)/30)*30
    ymax=math.ceil(max(float(r["peakMiB"]) for r in data)/200)*200
    for i in range(0,ymax+1,200):
        y=381-238*i/ymax
        body+=f'<path d="M90 {y:.1f}H915" stroke="#d5e0ec"/>'+text(74,y+6,i,15,gray,"end")
    for t in range(0,xmax+1,30):
        body+=text(90+825*t/xmax,410,f"{t} 秒",15,ink,"middle")
    for i,(engine,name,c) in enumerate([("fourth","默认解码",gray),("borrowed","复用 RGB",green),("limited","复用 + 限堆",blue)]):
        vals=[v for v in data if v["engine"]==engine]
        if not vals:continue
        peak=max(float(v["peakMiB"]) for v in vals)
        x=47+i*308
        body+=bar(x,96,30,c)+text(x+42,112,f"{name}   峰值 {peak:.2f} MiB",16,c,bold=True)
        pts=[]
        for v in vals:
            x=90+825*(float(v["start"])+float(v["end"]))/2/xmax
            y=381-238*float(v["peakMiB"])/ymax
            pts.append(f"{x:.1f},{y:.1f}")
            body+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{c}"/>'
        body+=f'<polyline points="{" ".join(pts)}" stroke="{c}" stroke-width="3" fill="none"/>'
    save("memory","连续上传时的服务端工作集（MiB）","每种配置独立启动一次，各 2,400 页   ·   每点为 15 秒内的采样峰值，最后一段截至响应结束",body,438)

if __name__=="__main__":
    throughput()
    web()
    for file in ["rounds.csv","width.csv","http.csv","memory.csv","quality.json","detect.csv","detect-long.csv"]:
        shutil.copyfile(O/file,base/"data"/("ocr-four-"+file))
    if (O/"budget.csv").is_file():
        shutil.copyfile(O/"budget.csv",base/"data/ocr-four-budget.csv")
