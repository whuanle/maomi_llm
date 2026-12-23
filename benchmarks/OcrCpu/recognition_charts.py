"""Generate charts for the dedicated v4 FP32 build from the acceptance CSVs."""
from recognition_report import OUT
from pathlib import Path
from xml.etree import ElementTree as ET
from statistics import median
from html import escape
import csv,sys,shutil

base=Path(sys.argv[1] if len(sys.argv)>1 else "../maomi-docs/docs/zh/maomi_runtime")
def csv_rows(name):
    with (OUT/name).open(encoding="utf8") as f:return list(csv.DictReader(f))

rounds=csv_rows("rounds.csv")
widths=csv_rows("width.csv")
http=csv_rows("cross-http.csv")
for name in ("rounds.csv","width.csv","cross-http.csv","quality.json","http.csv","memory.csv","soak.csv"):
    shutil.copyfile(OUT/name,base/"data"/("ocr-v4-"+name))

ink="#153249"
green,gray,amber,blue="#007568","#63738B","#B45309","#285AAD"
engines=[("verified","上一版",gray),("recfinal","专用包",green),("ov","OpenVINO",amber),("ort","ONNX Runtime",blue)]
def med(rows,engine,k,**kw):
    group=[float(x[k]) for x in rows if x["engine"]==engine and all(x[a]==b for a,b in kw.items())]
    assert len(group)==3
    return median(group)
def label(x,y,value,size=16,color=ink,align="start",bold=False):
    return f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{650 if bold else 400}" font-size="{size}" fill="{color}">{escape(str(value))}</text>'
def block(x,y,w,c):
    return f'<rect x="{x}" y="{y}" width="{w:.1f}" height="21" rx="4" fill="{c}"/>'
def save(name,title,sub,body,h):
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title caption" viewBox="0 0 920 {h}">'
        f'<title id="title">{title}</title><desc id="caption">{sub}</desc><rect width="920" height="{h}" rx="16" fill="#F5F8FC"/>'
        '<g font-family="Segoe UI,Microsoft YaHei,sans-serif">'+label(30,43,title,24,bold=True)+label(30,76,sub,16,"#425870")+body+"</g></svg>")
    ET.fromstring(svg)
    (base/"images"/f"ocr-v4-{name}.svg").write_text(svg,encoding="utf8")

body=""
for j,(task,desc,scale) in enumerate([("crop","裁剪到文字（行/秒）",.62),("page","文件到整页文字（页/秒）",18)]):
    x=200+j*355
    body+=label(x,122,desc,17,bold=True)
    for i,(e,name,c) in enumerate(engines):
        t=med(rounds,e,"rate",task=task,workers="4")
        y=146+i*48
        if j==0:body+=label(30,y+17,name,17,c,bold=True)
        body+=block(x,y,t*scale,c)+label(x+t*scale+10,y+17,f"{t:.2f}",17,c,bold=True)
save("rate","四核识别与整页 OCR 吞吐量","1,000 个裁剪、100 页不同图片，各三轮取中位数   ·   值越大越快",body,344)

body=""
for j in range(5):
    y=368-j*55
    body+=f'<path d="M85 {y}H866" stroke="#D4DFE9"/>'+label(71,y+5,5*j,15,gray,"end")
for i,(e,name,c) in enumerate(engines):
    x=94+i*195
    body+=f'<path d="M{x} 112h25" stroke="{c}" stroke-width="4"/>'+label(x+32,117,name,16,c,bold=True)
    pts=[]
    for j,(g,desc,n) in enumerate([("w96","≤96",127),("w192","97–192",338),("w320","193–320",239),
                                 ("w640","321–640",222),("w640plus",">640",74)]):
        x=131+170*j
        t=med(widths,e,"mean",group=g)
        y=368-11*t
        pts.append(f"{x},{y:.1f}")
        if not i:body+=label(x,396,desc,16,ink,"middle")+label(x,420,f"{n} 行",14,gray,"middle")
        body+=f'<circle cx="{x}" cy="{y:.1f}" r="4" fill="{c}"/>'
        if e=="recfinal":body+=label(x,y+24,f"{t:.2f}",16,c,"middle",True)
    body+=f'<polyline points="{" ".join(pts)}" stroke="{c}" stroke-width="3" fill="none"/>'
save("width","短行能节省多少时间？","四核每行平均毫秒数，越低越好   ·   按等比缩放到高 48 像素后的原始宽度分组",body,444)

body=""
for j,(key,desc,scale) in enumerate([("rate","吞吐量（页/秒）",17),("p95","客户端 P95（毫秒）",.104)]):
    x=200+j*355
    body+=label(x,121,desc,17,bold=True)
    for i,(e,name,c) in enumerate(engines[1:]):
        t=med(http,e,key)
        y=146+i*48
        if not j:body+=label(30,y+17,name,17,c,bold=True)
        body+=block(x,y,t*scale,c)+label(x+t*scale+10,y+17,f"{t:.2f}",17,c,bold=True)
save("web","8 路并发上传到返回整页文字","独立 Kestrel 实验宿主   ·   4 个物理核   ·   含排队、解码、检测、识别及 HTTP 传输",body,300)

windows=csv_rows("memory.csv")
ceiling=200*(1+int(max(float(r["peakMiB"]) for r in windows)/200))
body=""
for j in range(7):
    y=374-j*36
    body+=f'<path d="M86 {y}H878" stroke="#D4DFE9"/>'+label(72,y+5,f"{j*ceiling/6:.0f}",15,gray,"end")
for k,(field,desc,color) in enumerate([("peakMiB","峰值",amber),("medianMiB","中位数",green)]):
    lx=310+k*162
    body+=f'<path d="M{lx} 111h27" stroke="{color}" stroke-width="4"/>'+label(lx+40,117,desc,17,color,bold=True)
    pts=[]
    for j,row in enumerate(windows):
        x=86+(j+.5)*792/len(windows)
        v=float(row[field])
        y=374-v*216/ceiling
        pts.append(f"{x:.1f},{y:.1f}")
        body+=f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>'+label(x,y+(-12 if not k else 25),f"{v:.0f}",16,color,"middle",True)
        if not k:
            body+=label(x,403,f'{float(row["start"]):.0f}–{float(row["end"]):.0f} 秒',15,ink,"middle")
    body+=f'<polyline points="{" ".join(pts)}" stroke="{color}" stroke-width="3" fill="none"/>'
save("memory","连续上传 2,400 页时的服务端工作集（MiB）","8 路并发   ·   同一进程   ·   每 30 秒汇总采样，末段截至最后一次响应",body,430)
