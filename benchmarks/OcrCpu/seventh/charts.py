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

def make():
    table=data('median')
    for stage,file,title,sub,extra,foot in [
        ('det','detector','Tiny FP32 纯检测吞吐 · 张/秒','相同的 640 × 640 输入张量，四核三轮中位数，越高越好',
         [('OpenVINO',gold,'ov2')],'Maomi 同时处理四张图，OpenVINO 双流各用两个线程。两者都输出完整概率图。'),
        ('pages','pages','照片到文字 · 张/秒','包含读取、解码、检测、裁剪和逐框识别，四核三轮中位数，越高越好',
         [('OpenVINO',gold,'ov'),('PyTorch',blue,'torch')],'三方同权重。Maomi 两版都复用 RGB 缓冲，参考宿主按原实现解码。默认关闭方向复核。')]:
        plot(file,title,sub,names,[(label,color,[value(table,'rate',dataset=d,stage=stage,key=k) for d in sets])
            for label,color,k in [('Maomi 新版',green,'f7final'),('Maomi 原版',gray,'f7base'),*extra]],foot)
    quality=data('native-quality')
    plot('rotation','标注框内的字符错误率 · %','按原图划分开发组和留出组。这里只统计留出组，越低越好',
        ['RCTW-17 · 784 行','Total-Text · 1,545 个词框'],
        [(label,color,[value(quality,'cer',dataset=d,mode=k,part='holdout') for d in sets])
         for label,color,k in [('原识别',gray,'normal'),('双向旋转',green,'rotate')]],
        '仅对符合条件的低置信度竖长裁剪重试。2,329 个裁剪中有 221 个触发，额外推理 442 次。')
    http=data('http')
    plot('http','八路 HTTP 客户端延迟 · 毫秒','相同图片、同一台服务器、四个性能核，三轮 P95 中位数，越低越好',
        names,[(label,color,[value(http,field,dataset=d,engine=k) for d in sets])
            for label,color,k,field in [('原版总耗时',gray,'f5addr','ms95'),('新版总耗时',green,'f7final','ms95'),
                ('原版排队',gray,'f5addr','queueMs95'),('新版排队',blue,'f7final','queueMs95')]],
        '服务端排队包含在客户端总耗时内。各分位数独立计算，不能用两个 P95 相减估算推理时间。')

if __name__=='__main__':make()
