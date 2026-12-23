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
    assert len(selected) in (1,3,5,9)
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

def rounds():
    table=data('matrix')
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 395" role="img" aria-labelledby="title desc">',
        '<title id="title">双会话的五轮 P95 延迟</title><desc id="desc">每个点为一轮完整测试的 P95，纵轴相同，单位毫秒。</desc>',
        '<rect width="960" height="395" rx="16" fill="#f5f8fc"/>',
        '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#19324c" font-size="15">',
        '<text x="24" y="36" font-size="24" font-weight="700">两张图并行时的 P95 · 毫秒</text>',
        '<text x="24" y="66">每轮更换输入顺序与框架执行顺序。纵轴从零开始，每个点代表一轮，越低越好。</text>']
    engines=[('base',gray,'第八轮'),('final',green,'第九轮'),('ov',gold,'OpenVINO')]
    for i,(_,color,name) in enumerate(engines):
        x=525+135*i
        svg.append(f'<circle cx="{x}" cy="28" r="5" fill="{color}"/><text x="{x+12}" y="34">{name}</text>')
    limit=5*(1+int(max(float(x['p95']) for x in table if x['sessions']=='2')/5))
    for i,d in enumerate(sets):
        left=72+460*i
        svg.append(f'<text x="{left-40}" y="106" font-size="18" font-weight="700">{names[i]}</text>')
        for v in range(0,limit+1,5):
            y=346-210*v/limit
            svg.append(f'<path d="M{left} {y}h360" stroke="#d3dfef"/><text x="{left-12}" text-anchor="end" y="{y+5}">{v}</text>')
        for r in range(5):
            svg.append(f'<text x="{left+r*90}" y="375" text-anchor="middle">第 {r+1} 轮</text>')
        for k,color,label in engines:
            vs=[value(table,'p95',dataset=d,key=k,sessions='2',round=str(r)) for r in range(5)]
            pts=[(left+r*90,346-210*v/limit) for r,v in enumerate(vs)]
            points=' '.join(f'{x},{y:.2f}' for x,y in pts)
            svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{points}"/>')
            for (x,y),v in zip(pts,vs):
                svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="4.5" fill="{color}"><title>{label} {v:.2f} ms</title></circle>')
    (OUT/'rounds.svg').write_text('\n'.join(svg+['</g></svg>']),encoding='utf8')

def pairs():
    rows=data('pairs')
    assert len(rows)==8
    limit=5*(1+int(max(float(r[k]) for r in rows for k in ('p95Old','p95New'))/5))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 385" role="img" aria-labelledby="title desc">',
         '<title id="title">双会话独立复测</title><desc id="desc">每组两次运行使用相同图片顺序，数值为每轮的 P95 毫秒数。</desc>',
         '<rect width="960" height="385" rx="16" fill="#f5f8fc"/>',
         '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" font-size="15" fill="#19324c">',
         '<text x="24" y="37" font-size="24" font-weight="700">双会话独立复测 · P95 毫秒</text>',
         '<text x="24" y="67">灰点为第八轮，绿点为第九轮。每对使用相同的输入顺序，横轴从零起算，越靠左越快。</text>']
    for i,d in enumerate(sets):
        left=30+460*i
        svg.append(f'<text x="{left}" y="102" font-size="18" font-weight="700">{names[i]}</text>')
        for t,c in [(0,0),(limit/2,100),(limit,200)]:
            svg.append(f'<text x="{left+c+55}" y="130" text-anchor="middle">{t:g}</text>')
            svg.append(f'<path d="M{left+c+55} 138v190" stroke="#d2deea"/>')
        for x,label in [(304,'第八轮'),(380,'第九轮')]:
            svg.append(f'<text x="{left+x}" y="130" text-anchor="middle">{label}</text>')
        group=[r for r in rows if r['dataset']==d]
        for n,r in enumerate(group):
            y=159+48*n
            svg.append(f'<text x="{left}" y="{y+5}">第{n+1}对</text>')
            svg.append(f'<path d="M{left+55} {y}h200" stroke="#d2deea"/>')
            for spot,col,k,color in [(-3,304,'p95Old',gray),(3,380,'p95New',green)]:
                value_ms=float(r[k])
                svg.append(f'<circle cx="{left+55+200*value_ms/limit:.2f}" cy="{y+spot}" r="5" fill="{color}"/>')
                svg.append(f'<text x="{left+col}" y="{y+6}" text-anchor="middle" font-weight="600">{value_ms:.2f}</text>')
    svg.append('<text x="24" y="364">第 1、4 对先测第八轮，第 2、3 对先测第九轮。保留全部测量，不按机器负载筛选结果。</text></g></svg>')
    (OUT/'pairs.svg').write_text(chr(10).join(svg),encoding='utf8')

def make():
    table=data('median')
    for field,w,title,foot in [
        ('p95','2','双会话延迟 P95 · 毫秒','两张图共用四个性能核。每轮独立算 P95，再取五轮中位数，越低越好。'),
        ('rate','4','四会话吞吐 · 张/秒','每个会话各占一个核的计算预算。只计预载的输入张量到完整概率图，越高越好。')]:
        plot(field,title,'i5-13600KF，固定四个性能核，Tiny FP32 640 × 640，五轮中位数',names,
            [(label,color,[value(table,field,dataset=d,sessions=w,key=k) for d in sets])
             for label,color,k in [('Maomi 第八轮',gray,'base'),('Maomi 第九轮',green,'final'),('OpenVINO',gold,'ov')]],foot)
    layer=data('layer')
    plot('layer','5×5 逐通道卷积 · 微秒','每层 64 个通道，相同的合成输入、权重与偏置，单核交替测量九轮，越低越好',
        ['80 × 80','160 × 160'],[(label,color,[1000*value(layer,'ms',width=t,variant=k) for t in ('80','160')])
        for label,color,k in [('40 像素一组',gray,'0'),('80 像素一组',green,'1')]],
        '每次广播一个权重，更新的向量从 5 个增加至 10 个。这组数字只说明卷积本身的变化。')
    rounds()
    pairs()

if __name__=='__main__':make()
