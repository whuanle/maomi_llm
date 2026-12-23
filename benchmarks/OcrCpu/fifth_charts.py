"""Site figures derived from fifth-round data. No recognition output in exports."""
from fifth import O,FINAL
from fourth_charts import base,save,columns,med,bar,text,gray,green,amber,blue,ink
import csv,shutil

def read(name):
    with (FINAL/name).open(encoding='utf8') as f:return list(csv.DictReader(f))

def rate():
    names=[("第四轮",gray),("第五轮",green),("OpenVINO",amber),("ONNX Runtime",blue)]
    data=read("rounds.csv")
    groups=[]
    for task,label in [("rec-net","完整概率 · 行/秒"),("crop","裁剪到文字 · 行/秒"),("page","整页文件 · 页/秒")]:
        engines=["fourth-net","f5addr-net"] if task=="rec-net" else ["fourth","f5addr"]
        groups.append((label,[med(data,"rate",engine=e,task=task,workers="4") for e in engines+["ov","ort"]]))
    save("rate","四核识别和整页吞吐","1,000 行和 100 页   ·   每个引擎交替实测三轮   ·   每列独立刻度，越高越好",
        columns(names,groups),327,"five")

def time():
    stages=read("stages.csv")
    widths=read("width.csv")
    body=""
    for j,(key,label) in enumerate([("short","宽度 < 320"),("wide","宽度 ≥ 320")]):
        x=75+j*201
        for k,(e,c) in enumerate([("f5profile",gray),("f5addrp",green)]):
            v=med(stages,"usPerLine",engine=e,group=key,node="197")
            h=v*.116
            xx=x+k*79
            body+=f'<rect x="{xx}" y="{362-h:.1f}" width="69" height="{h:.1f}" fill="{c}" rx="4"/>'
            body+=text(xx+34,353-h,f"{v:.1f}",16,c,"middle",True)
        body+=text(x+74,390,label,16,ink,"middle")
    body+=text(36,126,"第 197 个节点 · 微秒/行",17,ink,bold=True)
    body+=text(506,126,"四核裁剪 · 平均毫秒/行",17,ink,bold=True)
    body+='<path d="M472 111 V402" stroke="#cbd5e1"/>'
    for i,label in enumerate(["宽度","样本","第四轮","第五轮"]):
        body+=text(556+i*105,172,label,16,ink,"middle",True)
    for i,(g,label) in enumerate(zip(["w96","w192","w320","w640","w640plus"],["≤96","97–192","193–320","321–640",">640"])):
        y=213+i*43
        body+=text(556,y,label,16,ink,"middle")
        body+=text(661,y,next(r["n"] for r in widths if r["group"]==g),16,ink,"middle")
        for j,(e,c) in enumerate([("fourth",gray),("f5addr",green)]):
            value=med(widths,"mean",group=g,engine=e)
            body+=text(766+j*105,y,f"{value:.2f}",17,c,"middle",True)
    for x,label,c in [(546,"第四轮",gray),(702,"第五轮",green)]:
        body+=bar(x,419,31,c)+text(x+42,435,label,16,c)
    save("time","按行宽拆开看耗时","左侧为单核调优集插桩，右侧为正式测试集   ·   宽度按缩放至高 48 后的像素数分组",body,460,"five")

def web():
    names=[("第四轮",gray),("第五轮",green),("第五轮 · 限两页",blue),("OpenVINO",amber),("ONNX Runtime","#6c589e")]
    data=read("http.csv")
    groups=[(label,[med(data,k,engine=e) for e in ["fourth","f5addr","two","ov","ort"]])
        for k,label in [("rate","吞吐 · 页/秒"),("p95","客户端 P95 · 毫秒"),("queueP95","排队 P95 · 毫秒")]]
    save("web","8 路并发整页 HTTP","4 核处理 8 路上传   ·   默认同时处理 4 页，蓝色组仅调整为 2 页   ·   每列独立刻度",columns(names,groups),370,"five")

if __name__=="__main__":
    rate()
    time()
    web()
    for f in ("rounds.csv","width.csv","stages.csv","http.csv","quality.json","channels.csv","long.csv","memory.csv"):
        shutil.copyfile((O if f=="channels.csv" else FINAL)/f,base/"data"/("ocr-five-"+f))
