"""Render the Chinese article's SVGs directly from the archived requests."""
import math,csv,html,json,statistics as st,shutil,sys
from pathlib import Path
from run import A,B
from acceptance import read,write
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../maomi-docs/docs/zh/maomi_runtime')
dest=root/'images'
data=root/'data'
data.mkdir(parents=True,exist_ok=True)
green,blue,grey,orange,ink,muted='#00796B','#285AAD','#74879C','#B75412','#142E45','#465E74'
def label(x,y,s,size=17,color=ink,anchor='start',bold=False):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{650 if bold else 400}" fill="{color}" text-anchor="{anchor}">{html.escape(str(s))}</text>'
def rect(x,y,w,h,col,r=5):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{col}"/>'
def frame(name,title,desc,h,body):
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {h}" role="img" aria-labelledby="title desc">'
        f'<title id="title">{html.escape(title)}</title><desc id="desc">{html.escape(desc)}</desc>'
        '<g font-family="Segoe UI, Microsoft YaHei, sans-serif">'+rect(0,0,920,h,'#F5F8FC',16)+
        label(32,43,title,24,ink,bold=True)+label(32,75,desc,16,muted)+body+'</g></svg>')
    (dest/f'ocr-cpu-{name}.svg').write_text(svg,encoding='utf8')
def bars(name,title,desc,rows,places=2,suffix='',upper=None):
    s=''
    scale=upper or max(v for _,v,_ in rows)
    for i,(text,val,color) in enumerate(rows):
        top=104+i*50
        width=540*val/scale
        s+=label(30,top+21,text,17)+rect(227,top,540,28,'#E6EDF4')+rect(227,top,width,28,color)
        s+=label(884,top+21,f'{val:,.{places}f}'+suffix,19,color,'end',True)
    frame(name,title,desc,116+len(rows)*50,s)
def line(name,title,desc,keys,series,upper,digits=0):
    s=''
    for j in range(5):
        y=340-50*j
        s+=rect(90,y,755,1,'#D7E1EB',0)+label(76,y+5,f'{upper*j/4:,.{digits}f}',15,muted,'end')
    xs=[100+730*i/(len(keys)-1) for i in range(len(keys))]
    for x,k in zip(xs,keys):s+=label(x,370,k,16,muted,'middle')
    for j,(key,ys,col) in enumerate(series):
        s+=rect(100+260*j,102,26,5,col,2)+label(135+260*j,110,key,16,col,bold=True)
        points=' '.join(f'{x:.1f},{340-200*y/upper:.1f}' for x,y in zip(xs,ys))
        s+=f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="3.5" stroke-linejoin="round"/>'
        for x,y in zip(xs,ys):
            sy=340-200*y/upper
            s+=f'<circle cx="{x}" cy="{sy}" r="5" fill="{col}" stroke="#fff" stroke-width="1.5"/>'
            if len(series)==1 or x==xs[-1]:
                offset=21 if j and abs(ys[-1]-series[0][1][-1]) < upper*.16 else -12
                s+=label(x,sy+offset,f'{y:,.{digits}f}',15,col,'middle',True)
    frame(name,title,desc,396,s)
def records(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def med(rows,field):
    assert len(rows)==3, (len(rows),field)
    return st.median(float(x[field]) for x in rows)
http=records(A/'http/ship-v4/rounds.csv')+[x for x in records(A/'http/primary/rounds.csv') if x['name'].startswith('v4-old-')]
write(data/'ocr-cpu-http.csv',http)
def h(n,key,version='new'):
    return med([x for x in http if x['name'].startswith(f'v4-{version}-c{n}-')],key)
rows=records(B/'rounds.csv')
groups=records(B/'groups.csv')
def matching(row,tag): return row['folder'] in ('results','aligned-test','final','ship-test') and row['run'].startswith(tag+'-r')
def metric(tag,key):return med([x for x in rows if matching(x,tag)],key)
def group(tag,group,key):return med([x for x in groups if matching(x,tag) and x['group']==group],key)
config=[('Maomi 优化前','page-stock-w4t1b1',grey),('ONNX Runtime','page-ort-w4t1',blue),
        ('OpenVINO','page-ov-w4t1',orange),('Maomi 优化后','page-ship-w4t1b1',green)]
bars('page','四核整页 OCR 吞吐量','页/秒，越高越好   ·   Tiny 检测 + v4 识别   ·   100 页 × 3 轮   ·   文件读取至完整结果',
    [(k,metric(tag,'rate'),c) for k,tag,c in config])
clients=[1,2,4,8,16,32]
line('scale','同时上传多少页能用满四核？','成功页/秒，越高越好   ·   本机 HTTP 整页宿主   ·   每档 100 页 × 3 轮',
     [f'{n} 路' for n in clients],[('成功吞吐量',[h(n,'rate') for n in clients],green)],14,2)
line('wait','请求增多时，等待主要发生在哪里？','毫秒，越低越好   ·   四核 HTTP   ·   各自计算 P95，两个分位数不能直接相减',
     [f'{n} 路' for n in clients],[('客户端 P95',[h(n,'ms95') for n in clients],blue),
     ('入队等待 P95',[h(n,'queueMs95') for n in clients],orange)],4000)
bars('memory','不同并发下的进程内存','采样峰值工作集，MiB   ·   四核 HTTP 整页宿主   ·   在途页面上限 4，排队上限 32',
     [(f'优化后  {n} 路',h(n,'peakMiB'),green) for n in clients]+[('优化前  8 路',h(8,'peakMiB','old'),grey)],1)
s=''
for i,(name,tag) in enumerate([('优化前','page-stock-w4t1b1'),('优化后','page-ship-w4t1b1')]):
    # Use one actual round with median throughput so the time shares sum to 100%.
    r=sorted([x for x in rows if matching(x,tag)],key=lambda x:float(x['rate']))[1]
    f=A/r['folder']/r['run']/'rows.jsonl'
    items=[json.loads(t) for t in f.read_text().splitlines()]
    total=sum(x['ms'] for x in items)/len(items)
    rec,det=float(r['recMs']),float(r['detMs'])
    x=120
    y=138+95*i
    s+=label(30,y+26,name,17,ink,bold=True)
    for v,col in [(det,blue),(rec,green),(total-rec-det,orange)]:
        width=755*v/total
        s+=rect(x,y,width,36,col,0)
        if width>42:s+=label(x+width/2,y+24,f'{100*v/total:.1f}%',15,'#fff','middle',True)
        x+=width
    s+=label(120,y+62,f'检测 {det:.1f} ms     识别 {rec:.1f} ms     读取、解码、裁剪等 {total-det-rec:.1f} ms',16,muted)
for i,(title,col) in enumerate([('检测',blue),('识别',green),('其他',orange)]):
    s+=rect(120+i*165,100,16,16,col,3)+label(145+i*165,114,title,16,col)
frame('stages','识别耗时占整页的多少？','每页平均耗时与占比   ·   四核各取吞吐居中的一轮   ·   100 页共 2,953 个文字框',334,s)
keys=['w96','w192','w320','w640','w640plus']
axis=['≤96','97–192','193–320','321–640','>640']
line('width','行宽与识别耗时','同一裁剪至文字，P50 毫秒，越低越好   ·   横轴为等高 48 后的原始宽度，超过 320 时整行压缩',
     axis,[(k,[group('crop-'+version+'-w4t1b1',x,'p50') for x in keys],col)
           for k,version,col in [('优化前','stock',grey),('优化后','ship',green)]],24,1)
q=read(A/'ship-test/crop-ship-w4t1b1-r0/accuracy.json')['groups']
bars('cer','超宽行的字符错误率更高','CER，越低越好   ·   1,000 个独立裁剪   ·   等高 48 后的宽度，分组包含不同来源与文本',
     [(f"{label} px  ·  {q['group:'+key]['lines']} 行",q['group:'+key]['cer']*100,orange if i>=3 else green)
      for i,(key,label) in enumerate(zip(keys,axis))],1,'%',100)
write(data/'ocr-cpu-rounds.csv',[x for x in rows if x['folder'] in ('results','aligned-test','one','all','detection','strict','final','mobile','hybrid','ship-test','ship-one','strict-final')])
write(data/'ocr-cpu-groups.csv',[x for x in groups if x['folder'] in ('results','aligned-test','final','ship-test')])
for item,filename in [(B/'http/compared.csv','compared.csv'),(B/'reference/reference-runs.csv','reference.csv'),
    (B/'http/web-results.csv','web.csv'),(B/'accuracy.json','accuracy.json'), (B/'requests.csv','requests.csv')]:
    shutil.copyfile(item,data/('ocr-cpu-'+filename))

compare=records(B/'http/compared.csv')
for chart,key,title,unit in [('http-rate','rate','8 路上传的完整 OCR 吞吐','成功页/秒，越高越好'),('http-cpu','cpuMs','每页实际消耗的 CPU 时间','CPU 毫秒/页，越低越好')]:
    bars(chart,title,unit+'   ·   同一个 Kestrel 宿主   ·   相同 4 核与 2,953 个框   ·   三轮中位数',
        [(labelText,med([x for x in compare if x['engine']==engine],key),color)
        for labelText,engine,color in [('Maomi 优化前','stock',grey),('ONNX Runtime','ort',blue),('OpenVINO','ov',orange),('Maomi 优化后','ship',green)]])
for feature,axis,title in [('boxes',['0–5','6–20','21–50','51–100','>100'],'每页框数与处理时间'),
                         ('MP',['≤0.25','0.25–1','1–2','2–3','>3'],'输入像素与处理时间')]:
    ids=[i for i in range(5) if any(x['group']==feature+str(i) and matching(x,'page-ship-w4t1b1') for x in groups)]
    series=[(k,[group(tag,feature+str(x),'p50') for x in ids],c) for k,tag,c in (config[0],config[-1])]
    line(feature.lower(),title,('横轴为每页检测框数' if feature=='boxes' else '横轴为冻结图片的百万像素数')+'   ·   P50 毫秒，越低越好   ·   各组文档内容不同',
        [axis[x]+' · '+next(row['n'] for row in groups if matching(row,'page-ship-w4t1b1') and row['group']==feature+str(x))+' 页' for x in ids],series,math.ceil(max(max(x[1]) for x in series)/200)*200)
samples=read(A/'http/soak/memory.json')
memory=[dict(seconds=t,rssMiB=rss/2**20,threads=threads) for t,rss,threads in samples]
write(data/'ocr-cpu-soak.csv',memory)
xs=list(range(0,100,10))
points=[[x['rssMiB'] for x in memory if t<=x['seconds']<t+10] for t in xs]
line('soak','连续 1,200 页的工作集变化','MiB   ·   横轴为各 10 秒窗口的终点   ·   8 路，100 页重复 12 次   ·   展示前 100 秒',
    [str(t+10)+' s' for t in xs],[('窗口峰值',[max(x) for x in points],blue),
    ('窗口中位数',[st.median(x) for x in points],green)],1000)

