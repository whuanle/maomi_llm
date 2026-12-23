"""Export the two service comparisons and the paired network benchmark to the docs repository."""
from specialized_report import D
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET
from html import escape
import csv,sys,shutil
root=Path(sys.argv[1] if len(sys.argv)>1 else "../maomi-docs/docs/zh/maomi_runtime")
def read(name):
    with (D/name).open(encoding="utf8") as f:return list(csv.DictReader(f))
net=read("rounds.csv")
http=read("http.csv")
for name in ("rounds.csv","http.csv","quality.json"):
    shutil.copyfile(D/name,root/"data"/("ocr-specialized-"+name))
green,blue,orange,gray="#00796B","#285AAD","#AB500F","#63788D"
def text(x,y,label,size=16,color="#142E45",anchor="start",weight=450):
    return f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{escape(str(label))}</text>'
def chart(name,title,sub,body,h=420):
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title sub" viewBox="0 0 920 {h}">'
        f'<title id="title">{escape(title)}</title><desc id="sub">{escape(sub)}</desc>'
        f'<rect width="920" height="{h}" rx="16" fill="#f5f8fc"/><g font-family="Segoe UI, Microsoft YaHei, sans-serif">'
        +text(30,43,title,24,weight=650)+text(30,75,sub,color="#465E74")+body+"</g></svg>")
    ET.fromstring(svg)
    (root/"images"/f"ocr-specialized-{name}.svg").write_text(svg,encoding="utf8")
def med(items,field):
    assert len(items)==3
    return median(float(row[field]) for row in items)
def service(series,n,metric):
    return med([x for x in http if x["series"]==series and x["clients"]==str(n)
        and (("-old-" in x["name"]) == (series=="tiny"))],metric)
body=""
for j,(task,label) in enumerate([("det-net","固定输入 → 完整概率"),("pixels","RGB 像素 → 有序文字框")]):
    top=110+j*176
    body+=text(30,top,label,17,weight=650)
    for i,(engine,tag,col) in enumerate([("cleanbase","上一版",gray),("ov","OpenVINO",orange),("dedicated","专用包",green)]):
        val=med([x for x in net if x["folder"] in ("paired","aligned-test") and x["engine"]==engine and x["task"]==task],"rate")
        y=top+16+i*40
        body+=text(32,y+18,tag)+f'<rect x="180" y="{y}" width="{val*4.4:.2f}" height="24" fill="{col}" rx="4"/>'
        body+=text(878,y+19,f"{val:.2f}",19,col,"end",650)
chart("det","四核文字检测吞吐量","张/秒，越高越好   ·   640 × 640 FP32   ·   100 页 × 3 轮   ·   两组分别计时",body,442)
body=""
for i,(metric,title,scale,unit) in enumerate([("rate","吞吐量",3," 张/秒"),("ms95","客户端 P95",1.35," ms"),("peakMiB","峰值工作集",.61," MiB")]):
    y=116+i*91
    body+=text(30,y+20,title,17,weight=650)
    for j,(series,tag,col) in enumerate([("tiny","上一版",gray),("adaptive","专用包 + 多会话",green)]):
        val=service(series,8,metric)
        body+=text(198,y+32*j+15,tag,16,col)
        body+=f'<rect x="380" y="{y-4+32*j}" width="{val*scale:.1f}" height="23" fill="{col}" rx="4"/>'
        body+=text(883,y+32*j+14,f"{val:.2f}"+unit,18,col,"end",650)
chart("web","8 路并发上传图片时的收益与内存成本","POST /v1/ocr/detect   ·   每版 300 次请求，全部成功   ·   工作集每 100 毫秒采样",body,390)
body=""
for i in range(5):
    y=340-i*49
    body+=f'<path d="M86 {y}H856" stroke="#d7e1eb"/>'+text(72,y+5,30*i,15,gray,"end")
for j,(series,tag,col) in enumerate([("adaptive","自适应调度",green),("tiny","上一版",gray),("exclusive","专用包单会话",orange)]):
    x=90+260*j
    body+=f'<path d="M{x} 107h24" stroke="{col}" stroke-width="5"/>'+text(x+34,113,tag,16,col,weight=650)
    pts=[]
    for i,n in enumerate([1,2,4,8,16,32]):
        x=105+145*i
        if not j:body+=text(x,373,f"{n} 路",16,gray,"middle")
        if j and n not in (1,8):continue
        v=service(series,n,"rate")
        y=340-v*196/120
        pts.append(f"{x},{y:.1f}")
        body+=f'<circle cx="{x}" cy="{y:.1f}" r="5" fill="{col}"/>'
        if not j or n==8:body+=text(x,y+(24 if j==1 else -13),f"{v:.1f}",16,col,"middle",650)
    if not j:body+=f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="3"/>'
chart("scale","四个会话何时用满四核？","检测吞吐量，张/秒   ·   共享一份模型权重   ·   两组单会话对照只测 1 路和 8 路",body,395)
body=text(228,117,"吞吐量（页/秒，越高越好）",17,weight=650)+text(568,117,"每页 CPU 时间（ms，越低越好）",17,weight=650)
for i,(engine,tag,col) in enumerate([("verified","Maomi.LLM",green),("ov","OpenVINO",orange),("ort","ONNX Runtime",blue)]):
    rows=[x for x in net if x["folder"] in ("cross","aligned-test") and x["engine"]==engine and x["task"]=="page"]
    y=142+i*58
    body+=text(32,y+21,tag,18,col,weight=650)
    for metric,x,k in [("rate",228,20),("cpuMs",568,.42)]:
        val=med(rows,metric)
        body+=f'<rect x="{x}" y="{y}" width="{val*k:.2f}" height="27" fill="{col}" rx="4"/>'
        body+=text(x+val*k+9,y+20,f"{val:.2f}",17,col,weight=650)
chart("page","从读取文件到有序文字的四核实测","同一批 100 张图片   ·   四个单线程执行者   ·   各三轮   ·   每轮识别 2,953 个区域",body,322)
