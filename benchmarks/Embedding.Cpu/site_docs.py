"""Update only the generated sections in the independent documentation checkout."""
from charts import *
def update(base,zh):
    def t(a,b):return a if zh else b
    lang='zh' if zh else 'en'
    def put(page,body):
        p=base/(page+'.md')
        s=p.read_text(encoding='utf8')
        begin='<!-- embedding-cpu-1226 -->'
        end='<!-- /embedding-cpu-1226 -->'
        if begin in s:
            before,rest=s.split(begin)
            _,after=rest.split(end)
        else:
            before=s.rstrip()+'\n\n'
            after='\n'
        p.write_text(before+begin+'\n\n'+body.strip()+'\n\n'+end+after,encoding='utf8')
    def fig(slug,title):return f'![{title}](images/embedding-cpu-{slug}.svg)'
    def link(name,title):
        return f'[{title}](/api/docs/{lang}/maomi_runtime/data/embedding-cpu-{name}.csv)'
    charts(base,zh)
    for name in ('rounds','summary','lengths','retrieval','numeric','requests'):
        shutil.copyfile(out/(name+'.csv'),base/'data'/('embedding-cpu-'+name+'.csv'))
    ms=models[:4]
    def http_row(m):
        x=web(m);ref=best(m,layer='http')
        return [short[m],fmt(web(m,1),'p95',2),fmt(x),fmt(x,'p95',2),fmt(x,'queue95',2),fmt(ref),ratio(x,ref)]
    online=table(t(['模型','单路 P95 ms','八路向量/s','八路 P95 ms','排队 P95 ms','ORT 向量/s','吞吐比'],['Model','1 client P95 ms','8 clients vec/s','8 clients P95 ms','Queue P95 ms','ORT vec/s','Ratio']),map(http_row,ms))
    def docrow(m):
        x=pick(m,'doc')
        return [short[m],fmt(pick(m,'doc','base')),fmt(x),fmt(x,'tps',0),fmt(x,'ms',0),fmt(x,'peak',0),fmt(x,'unloaded',0)]
    docs=table(t(['模型','原版段/s','新版段/s','有效词元/s','整批 ms','峰值 MiB','卸载后 MiB'],['Model','Old docs/s','New docs/s','Tokens/s','Batch ms','Peak MiB','After unload MiB']),map(docrow,ms))
    scores=table(t(['模型','问题 → 文档','R@1','R@5','R@10','MRR@10','nDCG@10'],['Model','Query → docs','R@1','R@5','R@10','MRR@10','nDCG@10']),
        [[short[x['model']],x['lang'][:2]+' → '+x['lang'][2:]]+[fmt(x,k,3) for k in ['r1','r5','r10','mrr','ndcg']] for x in qa if x['pair']=='NN' and (x['lang'] in ['zhzh','enen'] or x['model'] in [models[3],models[6]])])
    env=t('2026 年 12 月 26 日，本地开发版对比 `b1ff39d`。Windows x64，i5-13600KF 的四个性能核，.NET 11 Release JIT，AVX2/FMA。快速路径需显式开启。各轮分别计算再取三轮中位数，计时不含模型加载和预热。','December 26, 2026. Local development build versus `b1ff39d`. Windows x64, four performance cores of an i5-13600KF, .NET 11 Release JIT, AVX2/FMA. The fast path is opt-in. Figures are medians of three runs after loading and warm-up.')
    bulk=''
    if all(pickable(m,'bulk') for m in ms[:2]):
        bulk=table(t(['1,000 段','原版秒','新版秒','ORT 秒','截断数'],['1,000 docs','Old s','New s','ORT s','Truncated']),[[short[m]]+[f"{num(x,'ms')/1000:.2f}" for x in [pick(m,'bulk','base'),pick(m,'bulk'),best(m,'bulk')]]+[sum(x['truncated']=='True' for x in raw(out/f'fast-{m}-bulk-w4c8-r0.csv'))] for m in ms[:2]])
    if zh:
        article=f"""## 四核服务与已有知识库

{env}

### 用户发起一次查询要等多久

中文 BGE 的单路 P95 是 {fmt(web(ms[0],1),'p95',2)} ms。八个用户不断提交不同的问题时，每秒完成 {fmt(web(ms[0]))} 条，P95 为 {fmt(web(ms[0]),'p95',2)} ms。两个数分别回答单次交互延迟和繁忙服务的容量。这里的 BGE zh、BGE en 分别指中文和英文 small v1.5，MiniLM 是 L6 v2，mE5 和 mMiniLM 是两个多语模型。

{online}

{fig('p95','四个模型的八路 HTTP 延迟及 ONNX Runtime 对照')}

每轮使用 100 个不同问题，完整读取并校验向量。每个模型旧版 Web 只有一个忙时即拒绝的槽位。新版主档用 4 个执行名额，共享 4 个计算线程，队列 32 条，最长等 5 秒。BERT 系列与 MiniLM 遇到同配置的短句可合并至多 8 条，不主动延时。这里的 ORT 为 ONNX Runtime 1.20.1 CPU 加本地 Python HTTP 适配层，三种配置中 4 × 1 的吞吐最高。多语 E5 的吞吐低于该参考。其它三款模型吞吐较高，但排队和批次完成时间会拉长尾延迟。

{fig('saturation','1、8、32 路下每秒完整返回的向量数')}

例如，中文 BGE 在 32 路下的 P95 为 {fmt(web(ms[0],32),'p95')} ms。若前台延迟预算为 50 ms，建议先按 8 路控制在途数，批量建库分时执行。混入 32 个文档后，中文 BGE 查询 P95 为 {fmt(web(ms[0],mode='mixed'),'query95')} ms。等待队列满时会返回 429，等待超限会返回 504。重试也会占用客户端的总时限。

另按固定速率各跑三个 20 秒窗口，每 100 问循环一次，不缓存向量。中文 BGE 每秒投递 300 条、MiniLM 每秒 600 条，分别成功 18,000 和 36,000 条。从计划投递起算的 P95 中位为 51.48 和 31.11 ms。这里只验证分钟级负载。

### 批量导入和长文本

四个会话共用一份只读权重，每个会话独立处理一段。32 个真实段落取自 MLQA 开发集，中文 BGE 用中文，其余用英文。MiniLM 最多 256 词元，多语 MiniLM 最多 128，BGE 与多语 E5 最多 512。比较模型时还应核对截断数和有效词元数。

{docs}

{fig('docs','四会话离线编码的段落吞吐')}

下面另取测试集的 1,000 个不同段落，沿用原段落边界，无重叠。计时从提交文本到拿齐向量，含分词，不含写索引。ORT 采用单会话、四线程、逐条编码。

{bulk}

{fig('length','中文 BGE 从 8 至 512 词元的单句时间')}

长度实验用重复的 `a` 构造指定长度，不添加查询指令。业务文档应把指令和特殊词元一起计入上限。导入时设 `RejectTruncation = true`，将超长段落重新切块再编码，按新的段落 ID 更新索引。

{fig('memory','进程峰值工作集包含加载、重排和预热')}

快速路径把一部分矩阵重排为连续的 FP32 数据，多语 E5 多保留约 81 MiB 的数组，沿用原有常量预算。请分别看预算和进程工作集。模型释放后，GC 和系统仍可能保留部分已分配的页。

### 旧文档向量还能用吗

[MLQA V1](https://github.com/facebookresearch/MLQA) 测试子集每个方向有 100 问、1,000 段，标签来自原始问答对。按原文哈希固定抽样，优先补入同标题段落。含有答案的段落记为相关，未标注段落按不相关计。跨语言标注来自对应语言对。源数据采用 CC BY-SA 3.0。表中仅列常用方向，下载数据还包括单语模型的跨语言对照。

{scores}

{fig('quality','英文质量与八路 HTTP 吞吐，两种单位分别标注')}

例如英文查中文时，多语 MiniLM 的前十召回为 0.77，多语 E5 为 0.71。中文查英文时两者为 0.74 和 0.77。应按真实查询方向选择模型。

{fig('index','旧查询和旧文档为基准，比较其余四种组合的前十重合率')}

5 个模型合计 14 组方向，逐题做全库余弦排序。新旧查询、文档交叉以及交替混排时，首位变化均为零。MiniLM 在 [NFCorpus](https://semproc.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) 的 100 问、1,000 篇分级子集上也保持了相同前十，nDCG@10 为 0.3623。该研究子集含 1,057 条相关性标注，不能当作完整榜单。

同模型、权重摘要、精度、分词器、前缀、池化、截断和归一化配置不变时，可先保留原索引，小流量复核新查询。升级时保留旧向量和写入批号，回滚先恢复原查询编码器，再隔离新增批次。更换模型或向量定义时另建索引。近似检索还应固定探测参数再核对一次。

[逐轮与逐请求数据](appendix/04-benchmarks.md) · [全部模型的四核实测](appendix/01-model-performance.md) · [混合检索](05-search.md)"""
    else:
        article=f"""## Four-core serving and existing indexes

{env}

### How long does one query take?

Chinese BGE takes {fmt(web(ms[0],1),'p95',2)} ms at P95 with a single client. With eight clients sending distinct questions it delivers {fmt(web(ms[0]))} vectors/s at {fmt(web(ms[0]),'p95',2)} ms P95. The first figure describes an interaction. The second measures capacity under load. BGE zh and BGE en are the two small v1.5 models. MiniLM denotes L6 v2. The prefix m identifies multilingual E5 and MiniLM.

{online}

{fig('p95','HTTP P95 for four models compared with ONNX Runtime')}

Each run reads and checks the entire vector for 100 distinct questions. The old server rejected requests while a model slot was busy. The primary configuration uses four workers sharing four compute permits, 32 queue slots and a five-second queue deadline. BERT and MiniLM can combine up to eight compatible short requests already in the queue. ONNX Runtime 1.20.1 CPU runs behind a local Python HTTP adapter. Four workers with one thread each gave the best throughput of three ORT configurations. Multilingual E5 trails that reference. The other three models deliver higher throughput, though batch completion can increase tail latency.

{fig('saturation','Returned vectors per second with 1, 8 and 32 clients')}

Chinese BGE reaches {fmt(web(ms[0],32),'p95')} ms P95 at 32 clients. For a 50 ms interactive budget, start at eight outstanding requests and schedule imports separately. With 32 passages in the stream, query P95 measures {fmt(web(ms[0],mode='mixed'),'query95')} ms. A full queue returns 429. An expired queue wait returns 504. Budget any retries against the original deadline.

A separate fixed-rate replay cycled through 100 questions without vector caching for three 20-second windows. At 300 and 600 requests/s, Chinese BGE and MiniLM completed 18,000 and 36,000 requests respectively. Median P95 from scheduled arrival was 51.48 and 31.11 ms. This covers one minute per model.

### Bulk imports and long passages

Four independent sessions share the weights. The 32 real MLQA development passages are Chinese for Chinese BGE and English for the other models. MiniLM accepts 256 tokens, multilingual MiniLM 128, and BGE and multilingual E5 512. Check truncation and useful tokens alongside throughput.

{docs}

{fig('docs','Passage throughput with four sessions')}

The larger replay uses 1,000 distinct MLQA test passages with original boundaries and no overlap. Timing includes tokenization and ends with the final vector, before index writes. ORT uses a single four-thread session with batch size one.

{bulk}

{fig('length','Chinese BGE latency from 8 through 512 total tokens')}

The length sweep uses repeated `a` tokens without a query instruction. Count instructions and special tokens in the production limit. Set `RejectTruncation = true` on import, split oversized passages and write new passage IDs.

{fig('memory','Peak process working set including loading, packing and warm-up')}

The fast path rearranges selected matrices into contiguous FP32 panels. Multilingual E5 keeps about 81 MiB of extra arrays within the existing constant reservation. Track actual working set separately. The runtime and OS can retain pages after unload.

### Can the existing document vectors stay?

Each [MLQA V1](https://github.com/facebookresearch/MLQA) test subset has 100 questions and 1,000 passages per direction. A fixed hash selects questions and favors negatives from the same article. Original QA pairs supply the relevant passages, including cross-language labels. Unjudged passages count as irrelevant. MLQA uses CC BY-SA 3.0. The downloadable data includes the cross-language controls for monolingual models.

{scores}

{fig('quality','English retrieval quality and eight-client HTTP throughput with separate scales')}

For English questions over Chinese passages, multilingual MiniLM reaches 0.77 recall at ten versus 0.71 for multilingual E5. For Chinese questions over English passages the scores are 0.74 and 0.77. Match the test direction to the actual query language.

{fig('index','Top-ten overlap against old queries and old documents in four combinations')}

Full cosine search over 14 model and language combinations spanning five models produced zero top-one changes, including interleaved old and new documents. MiniLM also kept the same top ten on a graded [NFCorpus](https://semproc.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) subset with 100 questions, 1,000 documents and 1,057 judgments. Its nDCG@10 was 0.3623. These are subset results.

Keep the current index for a small rollout if model, weights, precision, tokenizer, prefixes, pooling, truncation and normalization match. Save the old vectors and ingestion batch IDs. To roll back, restore the old query encoder and isolate appended batches. Build a separate index for a changed vector space. Recheck approximate indexes with fixed search parameters.

[Per-run and per-request data](appendix/04-benchmarks.md) · [Four-core results for all models](appendix/01-model-performance.md) · [Hybrid search](05-search.md)"""
    put('10-embedding-eval',article)
    perf=table(t(['模型','旧版 429/100','新版成功/100','HTTP 向量/s','P95 ms','HTTP 峰值 MiB','离线段/s'],['Model','Old 429/100','New OK/100','HTTP vec/s','P95 ms','Peak MiB','Docs/s']),[
        [m,fmt(web(m,eng='base'),'rejected',0),fmt(web(m),'ok',0),fmt(web(m)),fmt(web(m),'p95'),fmt(web(m),'peak',0),fmt(pick(m,'doc'),'qps',2)] for m in models])
    put('appendix/01-model-performance','## '+t('嵌入模型的四核并发与建库','Embedding service and offline imports on four cores')+'\n\n'+env+'\n\n'+t('八路客户端每轮发送 100 条不同查询，旧版忙时即拒绝。HTTP 峰值按 20 毫秒间隔采样，离线为 32 段和四个独立会话。只有中文 BGE 使用中文输入。不同模型的词元上限和分词器会改变实际计算量。','Eight clients submit 100 distinct questions per run. The old server rejects busy requests. HTTP working set is sampled every 20 ms. Offline throughput uses 32 passages and four independent sessions. Only Chinese BGE uses Chinese inputs. Token limits and tokenizers change the amount of work.')+'\n\n'+perf+'\n\n'+t('两款 JevEmbed 的 32 段导入均超过 10 秒。请按真实段落长度规划后台任务。[查看检索质量与索引验证](../10-embedding-eval.md) · [复算原始记录](04-benchmarks.md)','Both JevEmbed models exceeded ten seconds for 32 passages. Size background jobs from real passage lengths. [Retrieval and index validation](../10-embedding-eval.md) · [Reproduce the figures](04-benchmarks.md)'))
    downloads=' · '.join(link(n,t(a,b)) for n,a,b in [('requests','主档逐请求','Primary requests'),('rounds','逐轮数据','Per-run data'),('summary','中位与范围','Medians and ranges'),('lengths','长度档','Lengths'),('retrieval','检索分组','Retrieval groups'),('numeric','数值偏差','Numerical checks')])
    example=raw(out/'rounds.csv')
    x=next(x for x in example if x['model']==ms[0] and x['mode']=='query' and x['layer']=='http' and x['engine']=='fast' and x['layout']=='w4b8t4p1c8' and x['round']=='0')
    rule=t(f"""用中文 BGE 复算一轮。筛选 `layer=http`、`engine=fast`、`model={ms[0]}`、`mode=query`、`layout=w4b8t4p1c8`、`round=0`，用成功数 100 除以 {num(x,'ms')/1000:.7f} 秒，得到 {fmt(x)} 条/秒。逐请求表筛选相同模型、引擎和轮次，将成功行的 `ms` 升序排列，第 95 条为 {fmt(x,'p95',3)} ms。逐条减去 `queue` 后再取 P95，得到 {fmt(x,'work95',3)} ms。三轮分别计算后再取中位数。空值表示未采集。

原生 API 主档为 `w4c8`，单路长度档为 `w1c1`。32 段和千段分别用 `doc` 与 `bulk`。有效词元/s 为 `tokens × 1000 / ms`。旧版、新版查询和文档依次记 O、N，混合库为 M。检索数据中 `NO` 是新查询查旧文档。按同一模型、方向与分组对比 `OO`。对照环境含 ONNX Runtime 1.20.1 CPU、PyTorch 2.6.0 CPU，Granite 与 Nomic 使用 PyTorch 2.8.0 CPU。四核隔离进程亲和性，其他核心的独立工作可能影响频率与共享内存带宽。""",f"""To reproduce the first Chinese BGE run, filter on `layer=http`, `engine=fast`, `model={ms[0]}`, `mode=query`, `layout=w4b8t4p1c8`, and `round=0`. Divide 100 successes by {num(x,'ms')/1000:.7f} seconds to obtain {fmt(x)} vectors/s. In primary requests, select the same model, engine and run. Sort successful `ms` values and take item 95 to get {fmt(x,'p95',3)} ms. Subtract each request’s `queue` before computing the new P95 of {fmt(x,'work95',3)} ms. Take medians only after computing each run separately. Blank cells denote unavailable measurements.

The native API uses `w4c8` for throughput and `w1c1` for serial lengths. Select `doc` for 32 passages and `bulk` for 1,000. Useful tokens/s equals `tokens × 1000 / ms`. O means old, N new and M mixed. In retrieval rows, `NO` means new queries against old documents. Compare with `OO` within the same model, direction and group. References include ONNX Runtime 1.20.1 CPU and PyTorch 2.6.0 CPU, with PyTorch 2.8.0 CPU for Granite and Nomic. Affinity isolates the four cores. Work on other cores can affect frequency and memory bandwidth.""")
    put('appendix/04-benchmarks','## '+t('复算嵌入模型的吞吐与排队','Recomputing embedding throughput and queue time')+'\n\n'+env+'\n\n'+downloads+'\n\n'+rule)
def pickable(m,mode):return any(x['model']==m and x['mode']==mode and x['rounds']=='3' and x['engine']=='ort' for x in rows)
if __name__=='__main__':
    if '--preview' not in sys.argv:check()
    requests=[]
    for m in models:
        for eng in ['base','fast']:
            for r in range(3):
                path=out/f'http-{eng}-{m}-query-w4b8t4p1c8-r{r}.csv'
                for row in raw(path):
                    row.setdefault('retries','0')
                    requests.append(dict(engine=eng,round=r,**row))
    emit('requests',requests)
    for lang in ['zh','en']:
        update(Path(os.getenv('MAOMI_DOCS','F:/workspace/maomi-docs/docs'))/lang/'maomi_runtime',lang=='zh')
