"""Regenerate the measured tables from R1 and R2 summary CSVs only."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import metrics as r1
from metrics import table,models,short,raw,num,span,fmt,ratio
rows=raw(here/'summary.csv')
def pick(m,mode='query',eng='new',layout='w4c8'):
    return next(x for x in rows if (x['model'],x['mode'],x['engine'],x['layout'])==(m,mode,eng,layout))
def http(m,v='new',c=8,mode='query',again=True):
    prefix='w4b1t1p0' if v=='ort' else 'w4b8t4p1'
    suffix='-new-greedy' if v=='greedy' else '-'+v+('-repeatAB' if again else '')
    return pick(m,mode,'ort' if v=='ort' else 'fast',prefix+'c'+str(c)+suffix)
def ref(m,mode):
    # A new measurement supersedes the identical parallel ORT configuration.
    options=[x for x in r1.rows if x['layer']=='api' and x['model']==m and x['mode']==mode
             and x['engine'] in ('torch','ort') and x['layout']!='w4t1b1' and x['rounds']=='3'
             and int(float(x['sent']))==(100 if mode=='query' else 32)]
    if m in models[:6]:options.append(pick(m,mode,'ort','w4t1b1'))
    return max(options,key=num)
def perf(mode):
    data=[]
    for m in models:
        a=pick(m,mode,'old');b=pick(m,mode);c=ref(m,mode)
        assert all(x['rounds']=='3' for x in [a,b,c])
        data.append([short[m],span(a,'qps',2),span(b,'qps',2),ratio(b,a),r1.refname(c),fmt(c,'qps',2),ratio(b,c),fmt(b,'ms',0),fmt(b,'tps',0)])
    return table(['模型','R1','R2','R2/R1','参考配置','参考','R2/参考','R2 总 ms','R2 词元/s'],data)
def stages(mode):
    return '、'.join(str(sum(num(pick(m,mode))>=k*num(ref(m,mode)) for m in models)) for k in (1,1.2,1.5))
def single(m):
    return [short[m]]+[fmt(pick(m,eng=e,layout='w1c1'),k,2) for k in ('p50','p95','p99') for e in ('old','new')]
def batch(m):
    old=r1.pick(m,'bulk')
    x=pick(m,'bulk')
    return [short[m],fmt(x,'tokens',0),fmt(old,'ms',0),span(x,'ms',0),fmt(x,'tps',0),ratio(x,old),fmt(r1.best(m,'bulk'),'ms',0)]
def compare(m,c=8,mode='query',again=True):
    a,b,o=[http(m,v,c,mode,again) for v in ('old','new','ort')]
    return [short[m],c,fmt(a),span(b),fmt(o),ratio(b,o),fmt(a,'p95'),fmt(b,'p95'),fmt(o,'p95'),fmt(b,'queue95'),fmt(b,'batch',2)]
def mixed(m):
    a,b,o=[http(m,v,8,'mixed') for v in ('old','new','ort')]
    return [short[m],fmt(a),fmt(b),fmt(o)]+[fmt(x,k) for k in ('query95','doc95') for x in (a,b,o)]
def greedy(m,c):
    a=http(m,'greedy',c);b=http(m,c=c)
    return [short[m],c]+[fmt(x,k,2) for k in ('batch','qps','p95','p99') for x in (a,b)]
def memory(m):
    a=pick(m,eng='old');b=pick(m)
    return [short[m]]+[fmt(x,k) for k in ('first','hot','peak','unloaded') for x in (a,b)]+[f"{num(b,'reserved')/2**20:.1f}"]
def report():
    top=models[:4]
    h=['模型','并发','R1/s','R2/s','ORT/s','R2/ORT','R1 P95','R2 P95','ORT P95','R2 排队 P95','平均批量']
    numeric=raw(here/'numeric.csv')
    retrieval=raw(here/'retrieval.csv')
    ranks=[x for x in retrieval if x['group']=='all']
    assert len(ranks)==740
    q=[x for x in ranks if x['set'].startswith('qa') and x['pair']=='NO' and x['previous']=='fast']
    assert len(q)==14
    main=[http(m,again=rep) for m in top for rep in (False,True)]
    assert all(num(x,'okMin')==100 and x['rounds']=='3' for x in main)
    primary=[http(m,again=False) for m in models]
    assert all(x['rounds']=='3' and num(x,'okMin')==100 for x in primary)
    minute=[x for x in rows if x['layout'].endswith('-minute')]
    assert len(minute)==2 and sum(num(x,'sent') for x in minute)==54000
    text=f'''# 第二轮测量表

R1 为已合并的快速实现，R2 为本轮快速实现。两版本都显式开启 FP32。测试条件与局限见[方法](README.md)。单位为有效向量/秒、毫秒和 MiB。每个单元取三轮中位，括号为三轮范围。[逐轮](rounds.csv)和[完整统计](summary.csv)另含 P50、P99、成功数、时限、排队、CPU、分配、工作集与每百万词元秒数。

## 公开 C# 入口

单会话连续提交 100 条不同查询。四个性能核可协作完成同一条请求。

{table(['模型','R1 P50','R2 P50','R1 P95','R2 P95','R1 P99','R2 P99'],[single(m) for m in top])}

并发吞吐用 4 个会话、8 路在途。从读取文本到独立向量。ORT 四条单线程请求使用本轮同机重跑，其他参考沿用[第一轮](../RESULTS.md)同权重、同样本三轮中位数。每档选择最快参考。首六款的 w4t1b1 为 ORT，t4b1、t4b8 为四线程批 1、8。full 表示使用全部 100 问或 32 段。达到参考的 1、1.2、1.5 倍的模型数，问题分别为 {stages('query')}，文档分别为 {stages('doc')}。

### 100 问

{perf('query')}

### 32 段

{perf('doc')}

### 追加交替复测

最初的 GTE、多语 MiniLM、Granite、Nomic 出现较宽的单轮范围。平台构建结束后按相同顺序再测三次，保留两组结果。表中仍列最初三轮数据用于完整矩阵，以下为独立复测。

{table(['模型','任务','R1/s','R2/s','R2/R1'],[[short[m],mode,span(a),span(b),ratio(b,a)] for m in [models[i] for i in (5,6,8,9)] for mode in ('query','doc') for a,b in [[pick(m,mode,v,'w4c8-repeatAB') for v in ('old','new')]]])}

### 单会话显式合批

每次最多 8 条，100 问或 32 段，4 个计算许可，按工作区拆分。此处计每秒有效向量。两版本均使用相同的合批接口。

{table(['模型','任务','R1/s','R2/s','R2/R1'],[[short[m],mode,span(a),span(b),ratio(b,a)] for m in [models[i] for i in (0,1,2,4,5)] for mode in ('query','doc') for a,b in [[pick(m,mode,v,'w1c8-batch') for v in ('old','new')]]])}

### 整库 1,000 段

R1 与 ORT 均为第一轮留档，ORT 为 t4b1。本轮用相同输入和种子生成全部向量。按模型实际截断后词元数计。

{table(['模型','有效词元','R1 总 ms','R2 总 ms','R2 词元/s','R2/R1','ORT 总 ms'],[batch(m) for m in top[:2]])}

## HTTP

4 个执行名额，C# 最多合批 8 条，ORT 每次一条、每条单线程。下表第一组在包验证和其他构建期间运行，部分轮次 CPU 受到明显干扰。随后按相同顺序复测，两个区块共 2,400 条 R2 八路短问全部返回有效向量。排队 P95 来自服务端，端到端 P95 来自客户端。

### 初测

{table(h,[compare(m,again=False) for m in top])}

### 独立复测

{table(h,[compare(m,c) for m in top for c in (1,8,32)])}

### 100 问与 32 段混合，八路在途

{table(['模型','R1/s','R2/s','ORT/s','R1 问 P95','R2 问 P95','ORT 问 P95','R1 段 P95','R2 段 P95','ORT 段 P95'],[mixed(m) for m in top])}

### 动态分批消融

同一个 R2 构建，0 按原上限收集，1 随等待任务数调整。多语 E5 只接受单条。

{table(['模型','并发','0 批量','1 批量','0 每秒','1 每秒','0 P95','1 P95','0 P99','1 P99'],[greedy(m,c) for m in top[:3] for c in (8,32)])}

### 其余模型的八路 HTTP

每轮 100 问。首四款见前表，其余模型同配置运行三轮。峰值为每 20 ms 采样的各轮最高值，加载过程未采样。

{table(['模型','最少成功','每秒向量','P95','P99','排队 P95','CPU ms/条','最高 MiB'],[[short[m],fmt(x,'okMin',0),span(x),span(x,'p95'),fmt(x,'p99'),fmt(x,'queue95'),fmt(x,'cpuPerVector',2),fmt(x,'peakMax',0)] for m in models[4:] for x in [http(m,again=False)]])}

### 持续到达

同一进程连续 60 秒，按固定到达率轮换 100 问，最多 64 路，未启用结果缓存。端到端时限从计划到达时刻开始，包括客户端等待。本次只测一分钟。

{table(['模型','发送','成功','429','504','传输失败','其他错误','实际每秒','计划起点 P95','500 ms 内','峰值 MiB','结束 MiB'],[[short[x['model']]]+[fmt(x,k,0) for k in ('sent','ok','rejected','expired','transport','errors')]+[fmt(x),fmt(x,'scheduled95'),fmt(x,'deadline',4),fmt(x,'peak'),fmt(x,'steady')] for x in rows if x['layout'].endswith('-minute')])}

### 突发、超时和恢复

故意把队列缩到 4 或把排队时限降至 8 ms，随后在同一进程降至一路。每格一轮，未重试。

{table(['模型','配置','成功','429','504','传输失败','其他错误'],[[short[x['model']],x['layout']]+[fmt(x,k,0) for k in ('ok','rejected','expired','transport','errors')] for x in rows if x['layout'].endswith(('-burst','-expire'))])}

## 内存

公开入口的查询档，首条包含 JIT 和延迟打包。热态、进程生命周期峰值和卸载后进程工作集均含运行时和映射页。最后一列是受控预算的高水位。

{table(['模型','R1 首条 ms','R2 首条 ms','R1 热态','R2 热态','R1 峰值','R2 峰值','R1 卸载','R2 卸载','R2 受控'],[memory(m) for m in models])}

## 精度与索引

[数值](numeric.csv)共 {sum(int(x['count']) for x in numeric):,} 组向量对照，包含不同模式和重复轮次。最大分量差 {max(num(x,'maxAbs') for x in numeric):.4g}，最小余弦 {min(num(x,'minCos') for x in numeric):.14f}，词元和截断不一致 {sum(int(x['mismatches']) for x in numeric)}。逐条见[vectors.zip](vectors.zip)。

[检索](retrieval.csv)分别对照最早普通版 base 和第一轮快速版 fast。[旧向量摘要](indexes.csv)与 ID 顺序配套。五种组合和两代基准共 {len(ranks)} 行全组指标。最小集合重合 {min(num(x,'overlap') for x in ranks):.3%}，最高首位变化率 {max(num(x,'topChangeRate') for x in ranks):.3%}，最高绝对指标下降 {max(num(x,'maxDrop') for x in ranks):.6g}。帮助集为 Top3，MLQA 为 Top10。下表为 R2 新查询查 R1 文档，语言代码按问题、文档排列。每行 100 问，候选 1,000 段。

{table(['模型','语言','R@1','R@5','R@10','MRR@10','nDCG@10','Top10 重合'],[[short[x['model']],x['lang']]+[fmt(x,k,4) for k in ('r1','r5','r10','mrr','ndcg','overlap')] for x in q])}
'''
    (here/'RESULTS.md').write_text(text,encoding='utf8')
if __name__=='__main__':report()
