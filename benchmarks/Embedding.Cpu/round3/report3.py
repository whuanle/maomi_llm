"""Generate the third report without running an inference process."""
from pathlib import Path
import sys,csv,json,re
from statistics import median
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'round2'))
import report2 as prior
from report2 import short,models,raw,num,table,fmt,span,ratio,r1
prior.rows=raw(here/'summary.csv')
pick,ref=prior.pick,prior.ref
def http(m,v='new',c=8,mode='query'):
    return prior.http(m,v,c,mode,False)
def sched(m,setting,c=8,mode='mixed'):
    return pick(m,mode,'fast',f'w4b8t4p1c{c}-sched-l{setting}')

def streams():
    data=[];logs=[]
    for m in models[:4]:
        for setting in ['4d8','2d8','2d2']:
            totals=[]
            x=sched(m,setting)
            for r in range(3):
                name=f'http-fast-{m}-mixed-w4b8t4p1c8-r{r}-sched-l{setting}'
                batch=raw(here/'raw'/(name+'.csv'))
                assert len(batch)==132 and all(z['status']=='200' for z in batch)
                assert len({z['key'] for z in batch})==132
                logs.extend(dict(run=name,**z) for z in batch)
                totals.append([max(num(z,'finishedMs') for z in batch if z['part']==p) for p in ('query','doc')])
            data.append(dict(model=m,setting=setting,queryEnd=median(t[0] for t in totals),
                docEnd=median(t[1] for t in totals),**{k:x[k] for k in ['query95','doc95','qps','peak']}))
    for name,rows in [('requests',logs),('streams',data)]:
        with (here/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return data

def describe(m,mode):
    a=pick(m,mode,'old');b=pick(m,mode);o=ref(m,mode)
    assert all(x['rounds']=='3' and x['sent']==x['ok'] for x in (a,b,o))
    return [short[m],span(a,'qps',2),span(b,'qps',2),ratio(b,a),r1.refname(o),fmt(o,'qps',2),ratio(b,o),fmt(b,'ms',0),fmt(b,'tps',0)]
def web(m,c):
    a,b,o=[http(m,v,c) for v in ('old','new','ort')]
    assert all(x['rounds']=='3' and x['sent']==x['ok'] for x in (a,b,o))
    return [short[m],c,fmt(a),span(b),fmt(o),ratio(b,o),fmt(a,'p95'),fmt(b,'p95'),fmt(o,'p95'),fmt(b,'queue95'),fmt(b,'batch',2)]
def schedrow(m,c):
    group=[sched(m,v,c) for v in (4,2,1)]
    return [short[m],c]+[fmt(x,k,2) for k in ('query95','doc95','qps') for x in group]
def report():
    ss=streams()
    content=['# 第三轮嵌入 CPU 实测','[方法与适用范围](README.md) · [逐轮](rounds.csv) · [中位与范围](summary.csv) · [构建摘要](build.csv)',
      '同一组四个性能核。R2 和 R3 均在 e7c6d5e 上显式允许 FP32 累加。时间用毫秒，工作集用 MiB，速率为成功向量/秒。括号内是三轮最小和最大值。']
    for mode,title in [('query','100 个不同问题'),('doc','32 个不同文档块')]:
        counts=[sum(num(pick(m,mode))>=factor*num(ref(m,mode)) for m in models) for factor in [1,1.2,1.5]]
        content+=['## '+title,
            '公开 C#，四会话八路在途。达到最快已测同权重参考的 1、1.2、1.5 倍的模型数分别为 '+ '、'.join(map(str,counts))+'。ORT 的 w4t1b1 为本轮重跑，其余参考取第一轮同样本记录。',
            table(['模型','R2/s','R3/s','R3/R2','参考配置','参考/s','R3/参考','R3 总 ms','R3 词元/s'],[describe(m,mode) for m in models])]
    content+=['## 单会话连续提交 100 问',table(['模型','R2 P50','R3 P50','R2 P95','R3 P95','R2 P99','R3 P99'],
        [prior.single(m) for m in models[:4]+[models[i] for i in (5,8,9)]]),
        '## 进程与受控内存','冷加载与首问分别计时。热态为预热后、正式计时前的进程工作集。卸载后可能有 GC 和映射页尚未归还。',
        table(['模型','R2 加载','R3 加载','R2 首问','R3 首问','R2 热态','R3 热态','R2 峰值','R3 峰值','R2 卸载后','R3 卸载后','R3 受控峰值'],
            [[short[m]]+[fmt(pick(m,eng=v),'load') for v in ('old','new')]+prior.memory(m)[1:] for m in models]),
        '## 1,000 段建库',table(['模型','词元','总 ms','段/s','词元/s','峰值'],[[short[m],fmt(x,'tokens',0),span(x,'ms',0),fmt(x),fmt(x,'tps',0),fmt(x,'peak')] for m in models[:2] for x in [pick(m,'bulk')]]),
        '## GTE 在不同并发方式下的吞吐',table(['任务','方式','R2/s','R3/s','R2 P95','R3 P95'],
            [[mode,layout]+[fmt(pick(models[5],mode,v,layout),k,2) for k in ('qps','p95') for v in ('old','new')] for mode in ('query','doc') for layout in ('w4c8','w1c8-batch')]),
        '## HTTP 单条请求','每轮预热后顺序测 1、8、32 路。ORT 用 Python HTTP 服务。所有成功响应均读完正文并检查向量、词元和请求对应关系。',
        table(['模型','并发','R2/s','R3/s','ORT/s','R3/ORT','R2 P95','R3 P95','ORT P95','R3 排队 P95','平均批量'],[web(m,c) for m in models[:4] for c in [1,8,32]]),
        '## 同一混合档的服务对照','每轮 8 路共同补位，R2、R3 均采用默认让行策略。',
        table(['模型','R2/s','R3/s','ORT/s','R2 问 P95','R3 问 P95','ORT 问 P95','R2 段 P95','R3 段 P95','ORT 段 P95'],
            [[short[m]]+[fmt(http(m,v,8,'mixed'),k) for k in ('qps','query95','doc95') for v in ('old','new','ort')] for m in models[:4]]),
        '## 共享在途上限的混合请求','同一调度构建，4、2、1 表示长文让行阈值。选项仅影响同时有人排队时的选择。每轮 100 问和 32 段。',
        table(['模型','并发']+[k+str(i) for k in ('问 P95 · ','段 P95 · ','条/s · ') for i in [4,2,1]],[schedrow(m,c) for m in models[:4] for c in (8,32)]),
        '## 独立建库客户端','查询始终最多 8 路。4d8 表示长文阈值 4、建库并发 8。问与段的完成时刻分别从本轮开始计到该类最后一个完整响应。[逐请求](requests.csv) · [汇总](streams.csv)',
        table(['模型','设置','问 P95','段 P95','问完成','段完成','合计/s','峰值'],[[short[x['model']],x['setting']]+[fmt(x,k) for k in ['query95','doc95','queryEnd','docEnd','qps','peak']] for x in ss]),
        '## 12 款模型八路查询','前四款各三轮，其余各一次。单轮只能检查运行情况。全部按完整成功响应计数。',
        table(['模型','轮数','成功总数','P50','P95','P99','条/s','工作集峰值'],[[short[m],x['rounds'],int(num(x,'ok'))*int(x['rounds'])]+[fmt(x,k) for k in ['p50','p95','p99','qps','peak']] for m in models for x in [http(m)]]),
        '## 过载和恢复','burst 限制队列为 4 条，expire 把等待上限压至 8 ms。随后各用单路查询检查恢复。',
        table(['模型','请求档','成功','429','504','传输失败','其他错误'],[[short[x['model']],x['layout']]+[fmt(x,k,0) for k in ['ok','rejected','expired','transport','errors']] for x in prior.rows if x['layout'].endswith(('-burst','-expire'))])]
    values=raw(here/'numeric.csv')
    ranks=[x for x in raw(here/'retrieval.csv') if x['group']=='all']
    matched=[x for x in raw(here/'matched.csv') if x['group']=='all']
    assert len(ranks)==740 and len(matched)==390
    content+=['## 数值和索引',
        f"[向量](numeric.csv)共 {sum(int(x['count']) for x in values):,} 次配对，含重复对照。最大分量绝对差 {max(num(x,'maxAbs') for x in values):.4g}，最小余弦 {min(num(x,'minCos') for x in values):.14f}。",
        f"[两代历史库](retrieval.csv)和 [R2 及补测](matched.csv)五种组合，全组最低集合重合率 {min(num(x,'overlap') for x in ranks+matched):.3%}，最高首位变化率 {max(num(x,'topChangeRate') for x in ranks+matched):.3%}。MLQA 取前十，帮助中心取前三。下表用新查旧库，matched 为英文 100 问对应的 100 个标注段落，不能与 1,000 段结果横比。",
        table(['模型','集','方向','文档','R@1','R@5','R@10','MRR@10','nDCG@10','重合','首位变化'],
            [[short[x['model']],x['set'],x['lang'],x['docs']]+[fmt(x,k,4) for k in ['r1','r5','r10','mrr','ndcg','overlap','topChangeRate']] for x in matched if x['pair']=='NO' and x['set']!='help'])]
    (here/'RESULTS.md').write_text('\n\n'.join(content)+'\n',encoding='utf8')
if __name__=='__main__':report()
