"""Synchronize the five R3 sections only. Keep earlier results and unrelated edits intact."""
from report3 import *
from charts import renderer
import os,shutil
site=Path(os.getenv('MAOMI_DOCS','F:/workspace/maomi-docs/docs'))
def update(page,text):
    a,b='<!-- embedding-r3 -->','<!-- /embedding-r3 -->'
    mark='<!-- /embedding-r2 -->'
    data=page.read_text(encoding='utf8')
    block=a+'\n'+text.strip()+'\n'+b
    if a in data:
        assert data.count(a)==data.count(b)==1
        data=data[:data.index(a)]+block+data[data.index(b)+len(b):]
    else:
        assert data.count(mark)==1 and b not in data
        data=data.replace(mark,mark+'\n\n'+block)
    page.write_text(data,encoding='utf8')

def write(lang):
    base=site/lang/'maomi_runtime'
    def t(zh,en):return zh if lang=='zh' else en
    def img(k,zh,en):return f'![{t(zh,en)}](images/embedding-r3-{k}.svg)'
    chart=renderer(base,'embedding-r3-',1200)
    labels=[short[m] for m in models[:4]]
    large=models[8:]
    names=[short[m] for m in large]
    versions=['R2','R3']
    ranks=[x for x in raw(here/'matched.csv') if x['group']=='all']
    subset=[x for x in ranks if x['set']=='matched']
    assert len(subset)==20
    links=[]
    for file,zh,en in [('summary','中位与范围','Summary'),('rounds','逐轮','Runs'),('lengths','长度','Lengths'),('numeric','误差','Errors'),('matched','检索','Retrieval'),('streams','混跑','Mixed load'),('requests','混跑明细','Requests')]:
        fn=f'embedding-r3-{file}.csv'
        shutil.copyfile(here/(file+'.csv'),base/'data'/fn)
        links.append(f'[{t(zh,en)}](/api/docs/{lang}/maomi_runtime/data/{fn})')

    chart('p95',t('建库期间的查询 P95 · 毫秒','Query P95 while indexing · ms'),
        t('8 路查询。图例中第一项为服务端让行阈值，第二项为客户端文档并发。','Eight query clients. Legend gives the server threshold and document client count.'),
        labels,[t('阈值 4 · 建库 8','Threshold 4 · docs 8'),t('阈值 2 · 建库 8','Threshold 2 · docs 8'),t('阈值 2 · 建库 2','Threshold 2 · docs 2')],
        [[num(sched(m,k),'query95') for m in models[:4]] for k in ('4d8','2d8','2d2')])
    chart('saturation',t('独占查询 · 成功向量/秒','Queries alone · successful vectors/s'),
        t('R3，四个执行名额，1、8、32 路各测三轮。','R3, four workers, three runs at each client count.'),[1,8,32],labels,[[num(http(m,c=c)) for c in (1,8,32)] for m in models[:4]],'line')
    chart('docs',t('建库吞吐 · 段/秒','Indexing throughput · passages/s'),
        t('相同的 32 段英文原文。各模型采用自身的分词和长度上限。','The same 32 English passages. Tokenization and limits vary by model.'),names,versions,[[num(pick(m,'doc',v)) for m in large] for v in ('old','new')],precision=2)
    chart('memory',t('建库时的进程峰值 · MiB','Peak working set during indexing · MiB'),
        t('含映射页和运行时开销。每轮先采样峰值，再取三轮中位。','Includes mapped pages and runtime overhead. Median of three sampled peaks.'),names,versions,[[num(pick(m,'doc',v),'peak') for m in large] for v in ('old','new')],precision=0)
    lengths=raw(here/'lengths.csv')
    ns=[8,16,32,64,128,256,384,512]
    chart('length',t('Granite 单句延迟 · 毫秒','Granite single-input latency · ms'),
        t('含特殊词元，横轴等距列出长度档。单会话无排队。','Token counts include special tokens. Equally spaced categories, one session.'),ns,versions,
        [[median(num(x,'runMs') for x in lengths if x['layout']=='w1c1' and x['model']==models[8] and int(x['requested'])==n and x['engine']==v) for n in ns] for v in ('old','new')],'line')
    chart('index',t('新旧向量的前十名重合率 · %','Top-ten overlap with R2 · %'),
        t('四个模型各用英文 100 问和对应的 100 段，取模型最低值。','Minimum over four models, each with 100 English queries and 100 labelled passages.'),
        ['R3 / R2','R2 / R3','R3 / R3',t('R3 / 混合','R3 / mixed')],[t('查询 / 文档','Query / document')],[[100*min(num(x,'overlap') for x in subset if x['pair']==p) for p in ('NO','ON','NN','NM')]])
    chart('quality',t('英文检索 · 召回与查询速度','English retrieval · recall and throughput'),
        t('量程分别为 100% 和 1,200 条/秒。1,000 段测试集测召回，开发集测 HTTP 吞吐。','Scales of 100% and 1,200/s. Test recall on 1,000 passages, dev for HTTP throughput.'),labels[1:],['Recall@10 (%)',t('8 路每秒向量','8-client vectors/s')],
        [[100*num(next(x for x in ranks if x['set']=='qa-en' and x['model']==m and x['lang']=='enen' and x['pair']=='NN'),'r10') for m in models[1:4]],[num(http(m)) for m in models[1:4]]])

    update(base/'01-download.md',t('第三轮开发版沿用原权重和分词文件。开启 FP32 累加且有 AVX2/FMA 时，Nomic 前五层门控投影多用 45 MiB，总面板 369 MiB。Granite 与 Nomic 各有 128 KiB 位置系数。按模型实例共享，服务冷启动还需预留首次重排时间。','The third local build uses the same model and tokenizer files. FP32 accumulation on AVX2/FMA packs five more Nomic gates, adding 45 MiB for a total of 369 MiB. Granite and Nomic each keep 128 KiB of rotary coefficients. Sessions share these per model. Allow time for initial packing on cold start.'))
    update(base/'05-search.md',t('边建库边处理查询时，可以用两个独立的并发上限。以多语 E5 为例，4 个执行名额下，保持 8 路查询、MAOMI_EMBEDDING_LONG_WORKERS=2，建库由 8 路降至 2 路后，短问 P95 从 88.9 降至 42.8 毫秒，32 段完成时间从 1.07 增至 1.17 秒。上线前要按自己的段长复测。[完整对照](10-embedding-eval.md)','Limit query and indexing concurrency separately. For multilingual E5 with four workers, eight query clients and MAOMI_EMBEDDING_LONG_WORKERS=2, reducing document clients from eight to two lowered query P95 from 88.9 to 42.8 ms. Time to finish 32 passages rose from 1.07 to 1.17 s. Test your own passage lengths before rollout. [Comparison](10-embedding-eval.md)'))
    docs=table(t(['模型','R2 问/s','R3 问/s','R2 段/s','R3 段/s','R3 建库秒数'],['Model','R2 Q/s','R3 Q/s','R2 docs/s','R3 docs/s','R3 doc sec']),[[short[m]]+[fmt(pick(m,k,v),'qps',2) for k in ('query','doc') for v in ('old','new')]+[f"{num(pick(m,'doc'),'ms')/1000:.2f}"] for m in models])
    online=table(t(['模型','R3 条/s','ORT 条/s','R3 P95','ORT P95'],['Model','R3/s','ORT/s','R3 P95','ORT P95']),[[short[m]]+[fmt(http(m,e),k) for k in ('qps','p95') for e in ('new','ort')] for m in models[:4]])
    mix=table(t(['模型','4d8 问 P95','2d8 问 P95','2d2 问 P95','4d8 段完成','2d2 段完成'],['Model','4d8 Q P95','2d8 Q P95','2d2 Q P95','4d8 docs done','2d2 docs done']),[[short[m]]+[fmt(x,'query95') for x in rows]+[fmt(x,'docEnd') for x in (rows[0],rows[-1])] for m in models[:4] for rows in [[x for x in raw(here/'streams.csv') if x['model']==m]]])
    worst=min(num(x,'overlap') for x in subset)
    changes=max(num(x,'topChangeRate') for x in subset)
    update(base/'10-embedding-eval.md','\n\n'.join([
        t('## 第三轮 · 查询和建库共用四核','## Third run · sharing four cores between queries and indexing'),
        t('Windows x64，i5-13600KF 的四个性能核，.NET 11 Release。R2、R3 都基于同一版运行时，使用相同文件和 FP32 快速路径。各档取三轮中位数。','Windows x64, four performance cores of an i5-13600KF, .NET 11 Release. Both builds use the same runtime, files and FP32 fast path. Each value is the median of three runs.'),
        t('### 一边回答问题一边导入文档','### Serving questions during an import'),
        t('100 问和 32 段分别补位，查询固定 8 路。4d8 表示长文让行阈值为 4、建库并发为 8。下表单位为毫秒，段完成从整轮开始计到最后一段返回。','Independent producers send 100 questions and 32 passages with eight query clients. In 4d8 the server threshold is four and eight document clients are active. Times in ms. Document completion is measured from the start of the run until the final passage returns.'),
        mix,img('p95','混跑时的查询尾延迟','Mixed query latency'),
        t('MAOMI_EMBEDDING_LONG_WORKERS 默认等于工作者数。设为 2 时，已有两条长文在途且短句排队，允许队首长文多让行几批。它无法抢占已经在算的文档。只调整阈值时 MiniLM 反而稍慢，建议优先限制后台并发。','MAOMI_EMBEDDING_LONG_WORKERS defaults to the worker count. With two long jobs running and the threshold set to two, more batches of queued short requests can pass a waiting long job. Running jobs cannot be preempted. MiniLM slowed slightly with the threshold change alone. Try limiting document clients first.'),
        t('### 查询独占服务','### Query-only load'),t('每轮 100 问、8 路 HTTP，读完整个向量，P95 单位为毫秒。ORT 使用四个单线程 ONNX Runtime CPU 请求和本地 Python 服务。','Each run sends 100 questions over eight HTTP clients and reads every vector. P95 is in ms. ORT uses four single-threaded ONNX Runtime CPU requests behind a local Python server.'),
        online,img('saturation','不同并发档的成功吞吐','Throughput by client count'),
        t('### 长文档与工作集','### Long passages and working set'),
        t('Granite 在局部层每行只看左右各 64 个词元，单独计算末层 CLS 时保持与完整层一致。Nomic 用额外 45 MiB 缓存五层门控投影。KaLM 与 Qwen3 从 128 词元起分块重排宽下投影，32 段分别用 11.535 秒和 14.068 秒，均未达到 10 秒目标。','Granite limits local attention to 64 tokens on each side. Its last CLS row matches the full layer. Nomic spends 45 MiB on five gate projections. KaLM and Qwen3 tile wide down projections from 128 tokens. They took 11.535 and 14.068 s for 32 passages, both above the 10 s target.'),
        img('docs','建库吞吐','Indexing throughput'),img('length','Granite 长度与延迟','Granite input length and latency'),img('memory','建库工作集','Working set while indexing'),
        t('### 索引兼容性','### Index compatibility'),
        t(f'沿用 14 个模型与语言组合的千段 MLQA 回放。另对 Granite、Nomic、KaLM 和 Qwen3 各取 100 个英语问题与对应的 100 个标注段落。五种新旧组合中，补测的最低前十名重合率为 {worst:.2%}，最高首位变化率为 {changes:.2%}。此结论限同模型、同精度、同前处理的精确余弦排序。',f'The 1,000-passage MLQA replay covers 14 model and language combinations. An additional slice pairs 100 English questions with their 100 labelled passages for Granite, Nomic, KaLM and Qwen3. Across five version combinations, this slice had a minimum top-ten overlap of {worst:.2%} and a maximum first-result change rate of {changes:.2%}. This covers exact cosine search within one model, precision and preprocessing recipe.'),
        img('index','新旧索引重合率','Index overlap'),img('quality','英文召回率与查询速度','English recall and speed'),
        t('[12 款模型数据](appendix/01-model-performance.md) · [下载第三轮记录](appendix/04-benchmarks.md)','[All 12 models](appendix/01-model-performance.md) · [Download third-run data](appendix/04-benchmarks.md)')]))
    update(base/'appendix/01-model-performance.md',t('## 第三轮嵌入 CPU 对照\n\n同一台 Windows 主机上的 C# 公开入口。四会话、八路在途，100 问与 32 段各三轮。相对第二轮在同一主线上的重建版本。','## Third embedding CPU run\n\nPublic C# API on one Windows machine. Four sessions, eight in flight, three runs of 100 queries and 32 passages. R2 was rebuilt on the same main revision.')+'\n\n'+docs)
    update(base/'appendix/04-benchmarks.md',t('## 第三轮嵌入记录\n\n主档按 old/new、w4c8、query/doc 筛选。pilot、window、beforeCLS 为开发构建。混跑明细为四款模型各三种独立生产者设置。按 run 分组，取 part=query 的第 95 个耗时和 part=doc 的最大 finishedMs。','## Third embedding run\n\nSelect old/new, w4c8 and query/doc for the main API comparison. Development runs carry pilot, window or beforeCLS tags. Mixed requests cover four models and three producer settings. Group by run, sort query times and take the 95th value, then take the maximum finishedMs for documents.')+'\n\n'+' · '.join(links))

if __name__=='__main__':
    for language in ('zh','en'):write(language)
