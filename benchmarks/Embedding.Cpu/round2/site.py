"""Update only the R2 sections in the independent site repository."""
from report2 import *
from charts import renderer
from statistics import median
import os,re,shutil
from pathlib import Path
site=Path(os.getenv('MAOMI_DOCS','F:/workspace/maomi-docs/docs'))
def update(page,body,after=None):
    start='<!-- embedding-r2 -->'
    end='<!-- /embedding-r2 -->'
    block=start+'\n'+body.strip()+'\n'+end
    text=page.read_text(encoding='utf8')
    if start in text:
        assert text.count(start)==text.count(end)==1
        text=text[:text.index(start)]+block+text[text.index(end)+len(end):]
    elif after:
        candidates=[s for s in text.splitlines() if after in s]
        assert len(candidates)==1,(page,after)
        line=candidates[0]
        text=text.replace(line,line+'\n\n'+block)
    else:text=text.rstrip()+'\n\n'+block+'\n'
    page.write_text(text,encoding='utf8')
def figures(base,t):
    chart=renderer(base,'embedding-r2-',1200)
    ms=models[:4]
    names=[short[m] for m in ms]
    versions=['R1','R2']
    reps=['old','new']
    chart('p95',t('8 路短查询 · P95 毫秒','Eight clients · HTTP P95 in ms'),t('应用预热后，独立复测三轮，每轮 100 问。客户端读取完整向量。','Three repeat runs of 100 distinct queries after warm-up. Includes reading the full vector.'),names,versions+['ONNX Runtime'],[[num(http(m,e),'p95') for m in ms] for e in reps+['ort']])
    chart('saturation',t('1、8、32 路的成功向量数/秒','Successful vectors per second by client count'),t('R2，四个计算名额。横轴为三个独立的并发档。','R2 with four worker slots. Three client counts measured separately.'),[1,8,32],names,[[num(http(m,c=c)) for c in (1,8,32)] for m in ms],'line')
    large=[models[i] for i in (7,9,10,11)]
    labels=[short[m] for m in large]
    chart('docs',t('较大模型 · 32 段总秒数','Larger models · seconds for 32 passages'),t('4 个独立会话。时间越短越好。各模型按自身上限截断。','Four independent sessions. Lower is faster. Token caps vary by model.'),labels,versions,[[num(pick(m,'doc',e),'ms')/1000 for m in large] for e in reps],precision=2)
    chart('memory',t('查询进程的热态工作集 · MiB','Warm working set · MiB'),t('同一模型由 4 个会话共享。含映射驻留和运行时内存。','Four sessions sharing one model. Includes resident mapped pages and the runtime.'),labels,versions,[[num(pick(m,eng=e),'hot') for m in large] for e in reps],precision=0)
    lengths=raw(here/'lengths.csv')
    ns=[8,16,32,64,128,256,384]
    chart('length',t('MPNet 单句耗时 · 毫秒','MPNet · milliseconds per input'),t('按词元档位等距显示，包含起止标记。每档取三轮中位数。','Total tokens including special tokens, equally spaced categories. Median of three.'),ns,versions,[[median(num(x,'runMs') for x in lengths if x['layout']=='w1c1' and x['model']==models[7] and int(x['requested'])==n and x['engine']==v) for n in ns] for v in reps],'line')
    q=[x for x in raw(here/'retrieval.csv') if x['previous']=='fast' and x['group']=='all' and x['set'].startswith('qa')]
    chart('index',t('与第一轮相比的 Top10 集合重合率 %','Top-ten overlap with R1 (%)'),t('14 个模型和语言组合中取最低值。每组 100 问查 1,000 段。','Minimum over 14 directions. Each uses 100 queries and 1,000 passages.'),['R2 / R1','R1 / R2','R2 / R2',t('R2 / 混合','R2 / mixed')],[t('查询版本 / 文档版本','Query version / passage version')],[[100*min(num(x,'overlap') for x in q if x['pair']==p) for p in ['NO','ON','NN','NM']]],precision=1)
    eng=ms[1:]
    chart('quality',t('英问查英文 · 召回率与速度','English questions and passages · recall and speed'),t('两个量程分别为 100% 和 1,200 条/秒。检索用留出集，速度用开发集。','Separate scales of 100% and 1,200 queries/s. Test split for recall, dev split for speed.'),names[1:],['Recall@10 (%)',t('每秒成功向量','Vectors per second')],[[100*num(next(x for x in q if x['model']==m and x['lang']=='enen' and x['pair']=='NN'),'r10') for m in eng],[num(http(m)) for m in eng]])
def write(lang):
    base=site/lang/'maomi_runtime'
    def t(a,b):return a if lang=='zh' else b
    figures(base,t)
    links=[]
    for name,zh,en in [('rounds','逐轮','Runs'),('summary','中位和范围','Summary'),('lengths','长度','Lengths'),('numeric','误差','Errors'),('retrieval','检索','Retrieval'),('requests','八路逐请求','Eight-client requests')]:
        f='embedding-r2-'+name+'.csv'
        shutil.copyfile(here/(name+'.csv'),base/'data'/f)
        links.append(f'[{t(zh,en)}](/api/docs/{lang}/maomi_runtime/data/{f})')
    update(base/'01-download.md',t('第二轮本地优化仍使用相同的权重和分词文件。允许 FP32 累加且支持 AVX2/FMA 时，MPNet 和 Nomic 各会按需建立 324 MiB 的投影副本，比第一轮各多 108 MiB。多个会话可共享同一加载实例。首次请求还要承担重排时间。','The second local build uses the same weights and tokenizer files. With FP32 accumulation enabled on AVX2/FMA, MPNet and Nomic each build 324 MiB of projection panels on demand, an extra 108 MiB per loaded model over R1. Sessions share the panels. Include the initial packing cost in cold-start measurements.'),'把 `LoadPacked` 换成' if lang=='zh' else 'Replace `LoadPacked` with')
    update(base/'05-search.md',t('升级时保留一份旧文档向量。先用新查询检索原库，再把每隔一条的文档替换成新版向量，比较前十名重合率与标注召回。第二轮测试同时检查了初始默认版和第一轮快速版的索引，详见[嵌入评测](10-embedding-eval.md)。','Keep the old document vectors during upgrades. Test new queries against the original index, then replace every other passage with its new vector. Compare top-ten overlap and recall against relevance labels. The [embedding evaluation](10-embedding-eval.md) covers indexes from both the initial default build and the first fast build.'),'BgeEmbeddingRuntime.PackedAdapter')
    img=lambda k,z,e:f'![{t(z,e)}](images/embedding-r2-{k}.svg)'
    online=table(t(['模型','R1 条/s','R2 条/s','ORT 条/s','R1 P95','R2 P95','ORT P95'],['Model','R1/s','R2/s','ORT/s','R1 P95','R2 P95','ORT P95']),[[short[m]]+[fmt(http(m,e),k) for k in ('qps','p95') for e in ('old','new','ort')] for m in models[:4]])
    bulk=' / '.join(f"{num(pick(m,'bulk'),'ms')/1000:.2f}" for m in models[:2])
    docs=table(t(['模型','R1 问/s','R2 问/s','R1 段/s','R2 段/s','R2 总秒数'],['Model','R1 Q/s','R2 Q/s','R1 docs/s','R2 docs/s','R2 doc sec']),[[short[m]]+[fmt(pick(m,k,v),'qps',2) for k in ('query','doc') for v in ('old','new')]+[f"{num(pick(m,'doc'),'ms')/1000:.2f}"] for m in models])
    ranks=[x for x in raw(here/'retrieval.csv') if x['group']=='all']
    assert len(ranks)==740 and max(num(x,'topChangeRate') for x in ranks)==0 and min(num(x,'overlap') for x in ranks)==1
    update(base/'10-embedding-eval.md','\n\n'.join([
        t('## 第二轮四核复测','## Second four-core run'),
        t('R1 是已合并的快速实现，R2 是后续本地开发版。两者都显式开启 FP32 累加，沿用相同的文件、角色、分词和截断规则。Windows x64，i5-13600KF 的四个性能核，.NET 11 Release。以下均为三轮中位数。','R1 is the merged fast build. R2 is a subsequent local build. Both opt into FP32 accumulation using identical weights, roles, tokenization and truncation. Windows x64, four performance cores on an i5-13600KF, .NET 11 Release. Values are medians of three runs.'),
        t('### 8 路 HTTP 与尾延迟','### Eight HTTP clients and tail latency'),
        t('每轮 100 个不同问题，从发请求到读完整个向量。P95 单位为毫秒。初测期间有其他编译任务，表中列出编译结束后的独立复测，两组记录均可下载。ORT 为本地 Python 服务上的 ONNX Runtime CPU，4 个单线程请求并行。','Each run sends 100 distinct queries. P95 in milliseconds includes reading the complete vector. Concurrent compilation affected the first block. The table shows a repeat after the builds finished. Both blocks are available for download. ORT uses ONNX Runtime CPU behind a local Python service with four single-threaded workers.'),
        online,img('p95','八路请求的 P95','Eight-client P95'),img('saturation','不同并发下的成功吞吐','Throughput by client count'),
        t('多工作者服务可设置 MAOMI_EMBEDDING_BALANCE=1。4 个工作者均忙且另有 4 条兼容短句等待时，先完成的工作者会先取最多 2 条。设为 0 可恢复原收集上限。多语 E5 仍逐条执行。','With MAOMI_EMBEDDING_BALANCE=1, if all four workers are busy and four compatible short requests are waiting, the first free worker takes up to two. Set it to 0 to restore the original collection limit. Multilingual E5 continues to run one input at a time.'),
        t('### 长文本与知识库','### Long inputs and indexing'),
        t(f'在四会话、八路在途条件下，中文 BGE 和 MiniLM 各自编码 1,000 个不同段落用时 {bulk} 秒。模型使用不同语言和长度上限。MPNet 和 Nomic 重新排列下投影，每个加载实例多用 108 MiB。KaLM 与 Qwen3 从 32 词元开始复用同一组键值，仍按各自的双向与因果规则计算。',f'With four sessions and eight outstanding requests, Chinese BGE and MiniLM encoded 1,000 distinct passages in {bulk} seconds respectively. Languages and token limits differ. Reordering the down projection adds 108 MiB per MPNet or Nomic instance. From 32 tokens, KaLM and Qwen3 reuse packed keys and values across query heads while preserving bidirectional and causal attention respectively.'),
        img('docs','32 段建库总耗时','Time to encode 32 passages'),img('length','MPNet 单句时间','MPNet latency'),img('memory','热态进程工作集','Warm working set'),
        t('### 新查询检索旧库','### New queries against existing vectors'),
        t('对照最初默认版与第一轮快速版，MLQA 的 14 个检索方向和 20 问帮助集在五种新旧组合中均无首位变化。MLQA 前十和帮助集前三集合完全重合。生产环境还要复查近似索引和分差很小的候选。','The five query and document combinations preserved the first result across 14 MLQA directions and the 20-question help set against both earlier builds. Top-ten sets on MLQA and top-three sets on the help set matched exactly. Check near ties and the production approximate index separately.'),
        img('quality','英文召回与速度','English recall and speed'),img('index','新旧索引重合率','Index overlap'),
        t('[全部模型复测](appendix/01-model-performance.md) · [下载第二轮记录](appendix/04-benchmarks.md)','[All models](appendix/01-model-performance.md) · [Download R2 records](appendix/04-benchmarks.md)')]),'<!-- /embedding-cpu-1226 -->')
    update(base/'appendix/01-model-performance.md',t('## 嵌入模型第二轮 · 本地开发版\n\n同一台四核 Windows 主机的公开 C# 入口。4 会话、8 路在途，100 问与 32 段各测三轮。R1 和 R2 均为快速路径。下表保留最初的全矩阵。GTE、多语 MiniLM、Granite、Nomic 的追加复测另见[数据](04-benchmarks.md)。','## Embeddings, second local build\n\nPublic C# entry point on the same four-core Windows machine. Four sessions, eight requests in flight, three runs of 100 queries and 32 passages. R1 and R2 both use the fast path. This table preserves the initial complete matrix. [Data](04-benchmarks.md) includes repeats for GTE, multilingual MiniLM, Granite and Nomic.')+'\n\n'+docs,'<!-- /embedding-cpu-1226 -->')
    update(base/'appendix/04-benchmarks.md',t('## 第二轮嵌入基准\n\n按相同模型、任务、布局和轮号筛选。old、new 分别是两次快速实现，repeatAB 是额外复测，greedy 表示关闭动态分批限制。每轮有效吞吐为成功数乘 1,000 除以整轮毫秒数。逐请求表只列四款主模型八路短问复测，按耗时升序取第 95 条得到 P95。','## Second embedding run\n\nFilter by model, workload, layout and run number. The two fast builds are old and new. repeatAB marks an additional block. greedy disables the adaptive batch cap. Divide successful responses by elapsed seconds for throughput. Request logs cover the four primary models in the eight-client repeat. Sort each 100-query run by time and take the 95th value for P95.')+'\n\n'+' · '.join(links),'<!-- /embedding-cpu-1226 -->')
if __name__=='__main__':
    logs=[]
    for f in sorted((here/'raw').glob('http-*-query-*c8-r*-repeatAB.csv')):
        logs.extend(dict(run=f.stem,**x) for x in raw(f))
    assert len(logs)==3600
    import csv
    with (here/'requests.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=logs[0]);w.writeheader();w.writerows(logs)
    for lang in ['zh','en']:write(lang)
