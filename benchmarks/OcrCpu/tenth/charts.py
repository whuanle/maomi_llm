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
    assert len(selected) in (1,3,4,5,9)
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

def report():
    layer=data('layer')
    plot('layer','检测头 3×3 卷积 · 单核毫秒','固定一张合成特征图，分别按 160 行和 8 行分片。每次测量都计算完整输出，越短越好。',
         ['整幅运行','每 8 行重新开始'],
         [(label,color,[value(layer,'ms',variant=k,stripe=s) for s in ('160','8')])
          for k,label,color in [('base','第九轮',gray),('compact','整行缓冲',blue),('small','逐块复制',blue),
                                ('direct','内部直读 G',blue),('direct-scalar','第十轮',green)]],
         '内部直读 G 使用 AVX2 Gather。第十轮改用标量取样后组装向量。两者的差距很小。')
    before=data('recheck')
    plot('recheck','上轮调度复测 · 双会话 P95 毫秒','同一套图片顺序交替运行两版。每组四轮，图中展示各轮 P95 的中位数。',names,
         [(label,color,[value(before,'p95',key=k,dataset=d) for d in sets])
          for k,label,color in [('eight','第八轮',gray),('base','第九轮',blue)]],
         '这是第八轮和第九轮的独立复测，未使用第十轮的检测头。')
    engines=[('base','第九轮',gray),('final','第十轮',green),('ov','OpenVINO',gold)]
    for field,title,hint in [('rate','四核纯检测 · 张/秒','越长越好'),('p95','四核纯检测 · P95 毫秒','越短越好')]:
        runs=data('matrix')
        plot(field,title,'固定四个性能核，各会话数下分别取五轮中位数。'+hint+'。',names,
             [(w+' · '+label,color,[value(runs,field,dataset=d,key=k,sessions=w) for d in sets])
              for w in ['1','2','4'] for k,label,color in engines],
             '左侧数字为会话数。模型、权重、输入相同，计时范围从预处理好的张量到完整概率图。')
    traces=data('nodes')
    plot('nodes','真实图片上的检测头 · 平均毫秒','RCTW-17 单会话，单独插桩。扣除五次预热，取 120 张图的算术平均。越短越好。',
         ['单核','四核'],
         [(label,color,[value(traces,'meanUs',key=k,cores=c,start='234')/1000 for c in ('1','4')])
          for k,label,color in [('oldtrace','第九轮',gray),('newtrace','第十轮',green)]],
         '记录节点 234 至 235 整段的墙钟耗时。四核值包含调度和等待其他线程结束的时间。')
    runs=data('one')
    plot('one','单核纯检测 · 张/秒','仅使用逻辑 CPU 2。单会话，三轮中位数，越长越好。',names,
         [(label,color,[value(runs,'rate',dataset=d,key=k) for d in sets]) for k,label,color in engines],
         'OpenVINO 使用静态 FP32 和复用缓冲。三种实现使用相同的输入顺序。')
    for field,title in [('rate','八客户端 HTTP · 张/秒'),('ms95','八客户端 HTTP · 客户端 P95 毫秒')]:
        plot('http-'+field,title,'在同一宿主的私有副本中替换检测专包。处理原始图片，三轮中位数。',names,
             [(task+' · '+label,color,[value(data(table),field,dataset=d,key=k) for d in sets])
              for table,task in [('service','检测'),('document','整页')] for k,label,color in engines[:2]],
             '检测调用产品 Web，整页调用本地测试宿主，包含裁剪和 v4 FP32 识别。')
    stages=data('stages')
    plot('stages','整页 HTTP 各阶段 · 毫秒','第十轮，先取每轮所有请求的平均耗时，再取三轮中位数。',names,
         [(label,color,[value(stages,field,dataset=d,key='final') for d in sets])
          for field,label,color in [('queueMs','排队',gray),('decodeMs','解码',blue),('detectMs','检测',green),('recognitionMs','识别与等待',gold)]],
         '按请求记录墙钟时间。识别含行任务等待，图中未列出上传、返回及其他开销。')
    memory=data('memory')
    width,height=960,340
    cap=100*(1+int(max(float(x['peakMiB']) for x in memory)/100))
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
         '<title>整页连续请求期间的工作集</title><desc>每个时间窗内的峰值和最后一次采样，单位 MiB。</desc>',
         '<rect width="960" height="340" rx="16" fill="#f5f8fc"/><g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#19324c" font-size="16">',
         '<text x="24" y="36" font-size="24" font-weight="700">整页连续 2,400 次请求 · 进程工作集 MiB</text>',
         '<text x="24" y="66">RCTW-17 循环 20 遍。橙线为各时间窗的采样峰值，绿线为最后一次采样。</text>']
    for i in range(5):
        y=283-48*i
        svg.append(f'<text x="64" y="{y+5}" text-anchor="end">{cap*i/4:.0f}</text><path d="M75 {y}h850" stroke="#d5deeb"/>')
    for field,color in [('peakMiB',gold),('lastMiB',green)]:
        pts=[]
        for i,r in enumerate(memory):
            x=90+810*i/(len(memory)-1)
            y=283-192*float(r[field])/cap
            pts.append(f'{x:.2f},{y:.2f}')
            svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"><title>{float(r[field]):.1f} MiB</title></circle>')
            if field=='lastMiB':
                svg.append(f'<text x="{x}" y="311" text-anchor="middle">{float(r["endSec"]):.1f} s</text>')
        svg.append(f'<polyline stroke="{color}" stroke-width="2.5" fill="none" points="{" ".join(pts)}"/>')
    (OUT/'memory.svg').write_text('\n'.join(svg+['</g></svg>']),encoding='utf8')

if __name__=='__main__':report()
