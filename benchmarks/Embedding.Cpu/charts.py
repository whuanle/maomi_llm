"""Static, local, bilingual benchmark figures. Only measured series, no interpolation."""
from metrics import *
from html import escape
import xml.etree.ElementTree as ET
colors=['#007b76','#3452a1','#ad541b','#7752a0']
def renderer(base,prefix="embedding-cpu-",speed_limit=1000):
    def chart(slug,title,sub,keys,legend,data,style='bar',precision=1):
        width=960
        height=460 if style=='line' else 152+len(keys)*(30*len(legend)+18)
        elements=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="title desc"><title id="title">{escape(title)}</title><desc id="desc">{escape(sub)}</desc>',
            f'<rect width="960" height="{height}" rx="16" fill="#f6f9fb"/>',
            '<g font-family="Segoe UI,Microsoft YaHei,sans-serif" fill="#172c40">']
        def label(x,y,s,size=18,anchor='start',weight='400',color='#172c40'):
            elements.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')
        def rect(x,y,w,h,c):
            elements.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{c}"/>')
        label(28,40,title,26,weight='700')
        label(28,72,sub,17,color='#485f75')
        for j,s in enumerate(legend):
            x=30+int(900/len(legend))*j
            rect(x,97,22,10,colors[j]);label(x+31,108,s,17,weight='600')
        mx=max(map(max,data))
        if style=='line':
            step=10**math.floor(math.log10(mx/4))
            step=math.ceil(mx/4/step)*step
            for i in range(5):
                y=404-i*64
                rect(80,y,820,1,'#cddbe6');label(65,y+6,i*step,16,'end')
            for j,k in enumerate(keys):label(92+795*j/(len(keys)-1),434,k,17,'middle')
            for i,vs in enumerate(data):
                pts=[(92+795*j/(len(keys)-1),404-64*v/step) for j,v in enumerate(vs)]
                st=' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
                c=colors[i]
                elements.append(f'<polyline fill="none" stroke="{c}" stroke-width="3.5" points="{st}"/>')
                for (x,y),v in zip(pts,vs):
                    elements.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{c}"><title>{v:.2f}</title></circle>')
        else:
            stride=30*len(legend)+18
            for i,k in enumerate(keys):
                y=130+i*stride
                label(28,y+15*len(legend)+3,k,18,weight='600')
                for j,vs in enumerate(data):
                    v=vs[i];w=630*v/([100,speed_limit][j] if slug=='quality' else mx)
                    rect(205,y+30*j,630,20,'#e3ebf0');rect(205,y+30*j,w,20,colors[j])
                    label(927,y+30*j+17,f'{v:.{precision}f}',18,'end','600',colors[j])
        elements.append('</g></svg>')
        dest=base/'images'/(prefix+slug+'.svg')
        dest.write_text('\n'.join(elements),encoding='utf8')
        ET.parse(dest)
    return chart

def charts(base,zh):
    def t(a,b):return a if zh else b
    chart=renderer(base)
    ms=models[:4]
    eng=[models[i] for i in [1,2,3,6]]
    names=[short[m] for m in ms]
    oldnew=[t('原版','Baseline'),t('快速路径','Fast path')]
    chart('p95',t('八路查询的端到端 P95 · 毫秒','Eight clients · HTTP P95 in ms'),t('每轮 100 条查询，读取完整向量。同一客户端，固定主配置与 ORT 调优档。','100 queries per run, entire vector read. Primary Maomi and tuned ORT on the same client.'),names,['Maomi','ONNX Runtime'],[[num(web(m),'p95') for m in ms],[num(best(m,layer='http'),'p95') for m in ms]])
    chart('docs',t('离线编码 · 每秒完成的段落数','Offline encoding · passages per second'),t('32 段真实文档，四个独立会话。各模型按各自长度上限截断。','32 real passages, four independent sessions. Model-specific token caps apply.'),names,oldnew,[[num(pick(m,'doc',e)) for m in ms] for e in ['base','fast']])
    chart('memory',t('编码期间的进程峰值 · MiB','Peak process working set · MiB'),t('每轮新进程，四个会话共享同一份权重。含首次加载和预热，取三轮中位数。','Fresh process per run, four sessions sharing weights. Includes load and warm-up. Median of three.'),names,oldnew,[[num(pick(m,'doc',e),'peak') for m in ms] for e in ['base','fast']],precision=0)
    chart('saturation',t('并发数与每秒成功向量数','Successful vectors per second by client count'),t('横轴为同时发起请求的客户端数，三个实测档。队列最多等待 32 条。','Three measured client counts on the horizontal axis. Up to 32 queued requests.'),[1,8,32],names,[[num(web(m,c)) for c in [1,8,32]] for m in ms],'line')
    chart('index',t('旧索引兼容性 · 前十重合率 %','Index compatibility · top-ten overlap (%)'),t('14 组方向各 100 问。按组取最小值，基准为旧查询配旧文档。','Minimum across 14 model and language pairs, 100 questions each. Baseline uses old vectors.'),[t('新查旧库','New / old'),t('旧查新库','Old / new'),t('新查新库','New / new'),t('新查混合库','New / mixed')],[t('与旧版共享的前十段落比例','Share of the original top ten retained')],[[min(num(x,'overlap') for x in qa if x['pair']==code)*100 for code in ['NO','ON','NN','NM']]],precision=0)
    chart('quality',t('英文检索 · 召回率与吞吐','English retrieval · recall and throughput'),t('两组横条分别按 100% 与 1,000 条/秒绘制。质量取测试集，速度取开发集。','Separate scales of 100% and 1,000 queries/s. Test split for quality, dev for throughput.'),[short[m] for m in eng],['Recall@10 (%)',t('每秒有效查询','Successful queries/s')],[[num(qscore(m,'enen'),'r10')*100 for m in eng],[num(web(m)) for m in eng]],precision=1)
    if any(x['mode']=='length' and x['layout']=='w1c1' and x['model']==ms[3] and x['rounds']=='3' for x in rows):
        chart('length',t('中文 BGE · 单句编码耗时（毫秒）','Chinese BGE · single-request time in ms'),t('横轴为含起止标记的总词元数，按档位等距显示。串行调用，四核可用。','Total tokens including special tokens. Equally spaced categories. One request at a time, four cores.'),list(lengths(ms[0],'fast')),oldnew,[list(lengths(ms[0],e).values()) for e in ['base','fast']],'line')
