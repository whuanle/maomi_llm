"""Static accessible site charts, regenerated only from aggregate tables."""
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape
import csv
OUT=Path(__file__).parent/'results'
def data(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))

def value(rows,field,**keys):
    selected=[float(x[field]) for x in rows if all(x[k]==v for k,v in keys.items())]
    assert len(selected) in (1,3)
    return median(selected)

def plot(file,title,sub,panels,series,foot):
    # Both panels start at zero and share a maximum. All rows carry a direct value label.
    h=166+len(series)*52
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {h}" role="img" aria-labelledby="title desc">',
         f'<title id="title">{escape(title)}</title><desc id="desc">{escape(sub+"。"+foot)}</desc>',
         f'<rect width="960" height="{h}" rx="16" fill="#f5f8fc"/>',
         '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#19324c">']
    def txt(x,y,t,size=17,weight=400,color='#19324c'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(t))}</text>')
    txt(24,35,title,24,700)
    txt(24,63,sub,16,400,'#44617b')
    limit=max(v for _,_,values in series for v in values)
    for panel,name in enumerate(panels):
        x=24+panel*460
        txt(x,102,name,19,650)
        for i,(label,color,values) in enumerate(series):
            y=119+i*52
            txt(x,y+19,label,16)
            v=values[panel]
            width=230*v/limit
            svg.append(f'<rect x="{x+127}" y="{y}" width="230" height="25" rx="4" fill="#e4eaf2"/>')
            svg.append(f'<rect x="{x+127}" y="{y}" width="{width:.3f}" height="25" rx="4" fill="{color}"/>')
            txt(x+368,y+19,f'{v:.2f}',17,650)
    txt(24,h-19,foot,15,400,'#44617b')
    (OUT/(file+'.svg')).write_text('\n'.join(svg+['</g></svg>']),encoding='utf8')

sets=['rctw','total']
names=['RCTW-17','Total-Text']
blue,green,gold,gray='#2565a9','#008677','#b86b18','#71849a'

def memory():
    import json
    from bench import ROOT
    samples=[]
    for key in ('json','raw'):
        path=ROOT/'long/total'/(key+'-0')/'memory.json'
        for t,b,n in json.loads(path.read_bytes()):
            samples.append((key,t,b/2**20,n))
    with (OUT/'memory.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['upload','seconds','rssMiB','threads'])
        writer.writerows(samples)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 410" role="img" aria-labelledby="title desc">',
         '<title id="title">Total-Text 连续 2,400 次整图请求的服务端工作集</title>',
         '<desc id="desc">八个客户端，四个性能核，按经过秒数绘制进程工作集，单位 MiB。</desc>',
         '<rect width="960" height="410" rx="16" fill="#f5f8fc"/>',
         '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" font-size="16" fill="#19324c">',
         '<text x="28" y="37" font-size="24" font-weight="700">连续 2,400 次整图请求 · 工作集 MiB</text>',
         '<text x="28" y="66">Total-Text 300 张照片循环八次，八个客户端，四个性能核，每种上传方式各启动一次服务。</text>']
    for i in range(0,1000,200):
        y=345-i*0.28
        svg.append(f'<path d="M72 {y}H875" stroke="#d2deea"/><text x="60" y="{y+5}" text-anchor="end">{i}</text>')
    for i in range(0,51,10):svg.append(f'<text x="{72+i*15}" y="371" text-anchor="middle">{i}</text>')
    svg.append('<text x="867" y="371">秒</text>')
    for key,name,color in [('json','JSON',blue),('raw','二进制',green)]:
        line=[(72+t*15,345-m*0.28) for k,t,m,n in samples if k==key]
        assert max(m for k,t,m,n in samples if k==key)==value(data('long'),'peakMiB',upload=key)
        points=' '.join(f'{x:.1f},{y:.1f}' for x,y in line)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.7" points="{points}"/>')
        svg.append(f'<text x="855" y="{line[-1][1]+5}" fill="{color}" font-weight="700">{name}</text>')
    svg.append('<text x="28" y="397" font-size="15">包括模型、缓冲区、托管堆和本机分配。每约 0.1 秒采样，瞬时峰值可能更高。</text></g></svg>')
    (OUT/'memory.svg').write_text('\n'.join(svg),encoding='utf8')

def make():
    table=data('final')
    for field,workers,title,foot in [
        ('rate','4','四会话纯检测 · 张/秒','每个会话各使用一个 CPU 核心的预算。只计预载张量到完整概率图，越高越好。'),
        ('p95','1','单会话纯检测 P95 · 毫秒','每次只处理一张图片，四个核共同计算。每轮独立求 P95，再取三轮中位数，越低越好。')]:
        plot(field,title,'同一份 Tiny FP32 权重，固定四个性能核，640 × 640 输入，三轮中位数',names,
             [(label,color,[value(table,field,dataset=d,key=key,sessions=workers) for d in sets])
              for label,color,key in [('Maomi 第八轮',green,'final'),('Maomi 第七轮',gray,'base'),('OpenVINO',gold,'ov')]],foot)
    plot('upload','服务端峰值工作集 · MiB','使用相同第七轮检测器，八路 HTTP 客户端，三轮中位数，越低越好',names,
        [(label,color,[value(data(f),'peakMiB',dataset=d,upload=key) for d in sets])
         for label,color,f,key in [('检测 JSON',gray,'webtest','json'),('检测二进制',green,'webtest','raw'),
                                   ('整图 JSON',gray,'document','json'),('整图二进制',blue,'document','raw')]],
        '检测使用产品 Web，整图使用含识别器的 Kestrel 基准程序。两种请求都返回相同的 JSON 结构。')
    memory()

if __name__=='__main__':make()
