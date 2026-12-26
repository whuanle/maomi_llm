"""Regenerate the main comparison from preserved timing and quality records."""
from metrics import *
def baseline(m,mode):return pick(m,mode,'base')
def trunc(m,mode):
    return sum(x['truncated']=='True' for x in raw(out/f'fast-{m}-{mode}-w4c8-r0.csv'))
def perf(mode):
    res=[]
    for m in models:
        x=pick(m,mode);o=baseline(m,mode);ref=best(m,mode)
        if not ref:continue
        res.append([short[m],span(o,'qps',2),span(x,'qps',2),ratio(x,o),refname(ref),span(ref,'qps',2),ratio(x,ref)])
    return table(['模型','旧版','快速','对旧版','最快参考','参考吞吐','对参考'],res)
def stages(mode):
    return '、'.join(str(sum(num(pick(m,mode))>=level*num(best(m,mode)) for m in models if best(m,mode))) for level in [1,1.2,1.5])
def outline(m):
    x=web(m);old=web(m,eng='base')
    return [short[m],fmt(old,'rejected',0),fmt(x,'okMin',0),span(x),span(x,'p95'),fmt(x,'p99'),fmt(x,'queue95'),fmt(x,'work95'),fmt(x,'cpuPerVector',2),fmt(x,'peakMax',0)]
def bulkrow(m):
    x=pick(m,'bulk');ref=best(m,'bulk');b=baseline(m,'bulk')
    return [short[m],trunc(m,'bulk'),fmt(x,'tokens',0),span(b,'qps'),span(x,'qps'),span(ref,'qps'),ratio(x,b),ratio(x,ref),f"{num(x,'ms')/1000:.2f}",fmt(x,'tps',0)]
def build():
    top=models[:4]
    q=raw(out/'numeric.csv')
    strict=[x for x in q if not (x['first'].startswith('base-minilm') and x['second'].startswith('base-minilm'))]
    maxdiff=max(strict,key=lambda x:num(x,'maxAbs'))
    native=[x for x in strict if x['first'].startswith('base-') and x['second'].startswith(('fast-','default-'))]
    worst=max(native,key=lambda x:num(x,'maxAbs'))
    changes=sum(num(x,'topChangeRate')*num(x,'n') for x in qa)
    assert all(x['pass']=='True' for x in q)
    total=[x for x in raw(out/'rounds.csv') if x['layer']=='http' and x['engine']=='fast' and x['mode']=='query' and x['layout']=='w4b8t4p1c8']
    assert len(total)==36 and sum(int(x['ok']) for x in total)==3600
    def single(m):
        x=pick(m,layout='w1c1');o=pick(m,layout='w1c1',eng='base')
        return [short[m],fmt(o,'p50',2),fmt(x,'p50',2),span(o,'p95',2),span(x,'p95',2),limit(m)]+[f'{lengths(m,e)[limit(m)]:.2f}' for e in ['base','fast']]
    def doc(m):
        x=pick(m,'doc')
        return [short[m],trunc(m,'doc')]+[fmt(x,k,d) for k,d in zip(['tokens','tps','ms','secPerMillion','cpuPerVector','cores','allocPerVector'],[0,0,1,1,2,2,0])]
    def memory(m):
        x=pick(m)
        return [short[m]]+[fmt(x,k,1) for k in ['load','first','loaded','firstRss','hot','steady','peak','unloaded']]+[f"{num(x,'reserved')/1048576:.1f}"]
    def rankrow(x):
        return [short[x['model']],x['lang']]+[fmt(x,k,4) for k in ['r1','r5','r10','mrr','ndcg','margin']]
    def stressrow(x):
        return [short[x['model']],x['layout'].split('-')[-1],x['layout'].split('-')[0].split('c')[-1]]+[fmt(x,k,0) for k in ['sent','ok','rejected','expired','retries']]+[fmt(x),fmt(x,'p95'),fmt(x,'scheduled95'),fmt(x,'deadline',3)]
    alt=[x for x in rows if x['layer']=='http' and x['model'] in top[:2] and x['mode']=='query' and x['engine']=='fast' and '-' in x['layout'] and 'tune' not in x['layout']]
    mg=web(top[0],mode='multi',prefix='w4b8t1p1')
    bulk=[bulkrow(m) for m in models[:2] if best(m,'bulk') and any(x['model']==m and x['mode']=='bulk' and x['engine']=='fast' for x in rows)]
    report=f"""# 嵌入推理、服务与索引验收

2026-12-26，Windows x64，i5-13600KF，逻辑处理器 0、2、4、6，.NET 11 Release JIT，AVX2/FMA。基线 b1ff39d。详见 [复跑步骤、权重与语料](README.md)、[模型缩写对应的目录 ID、角色和向量定义](MODELS.md)、[事前门槛](PLAN.md)。各项先逐轮计算，括号为三轮最小值至最大值。仅开发消融、边界、补充压力档与诊断用单独口径。

## 结论

- 在线八路，12 个模型各三轮，每轮 100 个不同问题，主档共 3,600 条全部成功，拒绝、超时、传输失败和重试为零。最差单轮时限内比例 {min(num(x,'deadline') for x in total):.1%}。与本地 ORT 服务同层比较，中文 BGE、MiniLM、英文 BGE 的吞吐分别为 {ratio(web(top[0]),best(top[0],layer='http'))}、{ratio(web(top[1]),best(top[1],layer='http'))}、{ratio(web(top[2]),best(top[2],layer='http'))}。多语 E5 为 {ratio(web(top[3]),best(top[3],layer='http'))}。四款的 P95 都高于最快吞吐 ORT 档，HTTP 未达到 1.2×。
- 公开 API 对比同权重、同样本的最快已测 CPU 参考，按 ≥1、≥1.2、≥1.5 倍累计，查询分别为 **{stages('query')}** 款，32 段建库分别为 **{stages('doc')}** 款。KaLM 和 Qwen3 均未达到十秒内完成 32 段的目标。不能把相对旧版或小批量的收益推及所有引擎。
- 5 款模型、14 组 MLQA 方向，每组 100 问查 1,000 段，五种组合首位变化 {changes:.0f}，Top10 最小集合重合 {min(num(x,'overlap') for x in qa):.1%}。同空间旧索引可进入小流量复核。跨模型、跨精度或分块变化需独立重建与验证。
- CPU 名额一致，参考进程没有接入 Maomi 受控预算。开发工作站其余核心存在其他任务，特别是后期两款 JevEmbed 部分轮次与追加参考测量。受频率和带宽影响，范围重叠或几个百分点的差距均不能视为稳定胜出。没有 AMD 和 AVX-512 结论。

## 一、单次查询与长文本

原生单会话每轮 100 个真实问题。右侧为单会话按模型上限构造的一个输入，单位毫秒，含首尾标记。合成长句不加检索指令，表中的上限耗时取三个独立进程的中位数。

{table(['模型','原 P50','新 P50','原 P95','新 P95','总词元','原上限 ms','新上限 ms'],map(single,top))}

[全长度](results/lengths.csv) 包含指定档位及前后一位。原生 12 模型 + MiniLM 三种 GGUF 在 w4c8 逐项比对词元、截断和向量，超限再用 RejectTruncation 验证拒绝。单会话 w1c1 用于延迟。JevEmbed 1,024 词元另有[上游数值对照](encoder-checks/jev-long.json)。有效长度不同的模型不能按同一计算量解释。

## 二、公开 API 吞吐

四个独立会话、八路在途、无结果缓存，分别取各配置三轮中位数后选参考。每秒有效向量，含分词到独立输出。BGE zh 用中文，其他用英文。ORT 为同源 FP32 ONNX，torch 为上游 Transformers eager。t4b1 / t4b8 为 4 线程批 1 / 8，w4t1b1 为 4 个单线程请求并行。Jev 的 full 表示 100/32 条完整重跑，早期 16/4 条样本仅用于数值检查。全部测试分时执行，原生前后交替，框架按阶段运行，不能视为配对置信区间。

### 100 个问题

{perf('query')}

### 32 个段落

{perf('doc')}

{table(['模型','截断','词元','词元/s','整批 ms','秒/百万词元','CPU ms/条','核数','分配 B/条'],map(doc,models))}

多语 MiniLM 有 26/32 段被截断，不能凭段落数声称它跑完了等量内容。长文建议在角色化后按总词元切块并记录偏移；线上查询与离线导入分开限流。

### 千段知识库

冻结参数后重放 MLQA 原段。计时只到向量完成，单独验证写入与检索。每轮随机重排，顺序为旧版、ORT、新版，第二轮反转。ORT 对照固定 t4b1。每行三个吞吐列均为段/秒。

{table(['模型','截断','词元','旧版','快速','ORT','对旧版','对 ORT','快速秒','词元/s'],bulk)}

### 显式批处理

{table(['模型','独立会话问题/s','显式批问题/s','独立会话段/s','显式批段/s'],[[short[m]]+[fmt(pick(m,mode,layout=l)) for mode in ['query','doc'] for l in ['w4c8','w1c8-batch']] for m in top[:3]])}

显式批每次提交至多 8 条，尾批 4 条，紧凑拼接无跨句填充；词元预算装不下的整句进入下一轮。四核持续有积压时，实测优先使用四个独立会话。显式批适合调用方已有短句分组的情况。详见 [批处理和快照验证](bert.md)。

## 三、HTTP 主档与容量

每轮 100 条，八个闭环客户端，原生服务使用同一份权重，四个执行槽共享四核，单批上限 8，空闲时不等待合批。32 条队列，等待上限 5 秒。CPU 是进程累计毫秒/成功条，P95、P99 为毫秒。峰值为三轮最高采样 MiB。旧版大量 429 时的成功请求延迟不能代表完整服务能力。仅列旧版拒绝条数中位，成功条数取新版最少一轮。

{table(['模型','旧 429','新成功','成功/s','P95','P99','排队 P95','逐条扣排队 P95','CPU','峰值'],map(outline,models))}

{table(['模型','本地 HTTP/s','ORT HTTP/s','吞吐比','本地 P95','ORT P95','平均合批条数'],[[short[m],span(web(m)),span(best(m,layer='http')),ratio(web(m),best(m,layer='http')),fmt(web(m),'p95'),fmt(best(m,layer='http'),'p95'),fmt(web(m),'batch',2)] for m in top])}

ORT 适配层比较 1×4、4×1、1×4 配合动态批 8，均为 4×1 吞吐最高。Python HTTP、序列化和连接复用在内。各层耗时不可简单相减得到适配层成本。[剖析](profile/README.md) 独立测得中文 BGE 快速查询快照复制约 0.004 ms，向量 JSON 约 0.072 ms，保留独立结果复制。

### 饱和与混合

{table(['模型','1 路/s','8 路/s','32 路/s','32 路 P95','纯建库段/s','混合成功/s','问题 P95','文档 P95'],[[short[m]]+[fmt(web(m,c)) for c in [1,8,32]]+[fmt(web(m,32),'p95'),fmt(web(m,mode='doc'))]+[fmt(web(m,mode='mixed'),k) for k in ['qps','query95','doc95']] for m in top])}

100 问与 32 段按固定次序混排，每轮均验证请求对应关系。混合吞吐含两种向量。四模型同时加载，100 问按位置轮流分派，合计 {span(mg)} 条/s，P95 {span(mg,'p95')} ms，峰值 {fmt(mg,'peakMax')} MiB。没有跨模型拼批。中文 BGE 单轮补测 2、4、16 路分别为 {'、'.join(fmt(web(top[0],n)) for n in [2,4,16])} 条/s。长任务开始执行后不可抢占，排队中的长句最多允许三批短句优先。

{table(['模型','1×4','2×2','4×1','1×4 批8','2×2 批8','4×1 批8','动态借用'],[[short[m]]+[fmt(web(m,suffix='-tune',prefix=f'w{w}b{b}t{t}p1')) for w,b,t in [(1,1,4),(2,1,2),(4,1,1),(1,8,4),(2,8,2),(4,8,1),(4,8,4)]] for m in top])}

上表为单轮调参，线程设置 t 只直接约束 BERT 单批投影。MiniLM、Encoders 的借核按各自内核执行，多语 E5 为逐条处理。整机负载存在波动，以三轮主档评估容量。

### 固定到达、拒绝与恢复

{table(['模型','档位','并发上限','提交','成功','最终 429','504','重试','成功/s','P95','按计划 P95','时限内'],map(stressrow,alt))}

- default 指默认单工作槽、普通精度，受控上限统一设为 2 GiB。one 只用一个核心。latency 禁用跨请求合批；repeat 为同一问题，template 约半数为同一问题。这些行不参与不同用户成绩。冷启动和预热分列，无查询、分词结果或最终向量缓存。
- rate 是每秒计划投递数，单轮只有 100 题，瞬时结果不能当持续容量。soak 将 100 问循环 20 次。中文 BGE 200/s、MiniLM 350/s 的 2,000 次回放均完整成功，只验证约 10 和 5.7 秒的连续负载。另用 steady 固定到达率，每模型单进程连续测三个 20 秒窗口，窗口间完成上一轮采样和写盘。中文 BGE 300 条/s、MiniLM 600 条/s 共 18,000 与 36,000 条，全部成功且在 500 ms 内。按计划投递时间算 P95 中位为 51.48 和 31.11 ms，最大采样工作集 228.13 和 191.98 MiB。此处循环同一批 100 问，没有响应缓存。分钟级复测不证明小时级稳定性。
- burst 缩短队列到 4 条。expire 以 8 ms 作为等待限额，首次 JIT 的预热 504 允许重新预热，正式计时零重试。异常后同进程单路均恢复 100/100。retry 刻意在 429 后延迟 5、10、20 ms，至多重试三次，体现过密重试的代价，生产应尊重 Retry-After。客户端单条逻辑耗时含重试，重试档不用于解释纯服务时间。
- 建议启用 4 个 CPU 名额和 4 个执行槽，按同配置短句最多 8 条、队列 32、无主动凑批等待启动。请求方限制八路并发。排队时限必须小于业务总时限并预留计算和传输时间，实测默认的 5 秒不是 500 ms 硬保证。按 P95 50 ms 的例子，多语 E5 混合查询已超限，后台导入应错峰。实际设置见 [服务文档](web.md)。

## 四、内存与算子取舍

原生查询主档，加载与首次调用为 ms，其余为 MiB。加载后尚未触碰所有映射页。预热后四个会话共享权重，分别持有临时状态。Jev 只预热两条，因此稳态比预热更能反映四会话占用。工作集并不等于受控额度。

{table(['模型','加载','首次','加载后','首次后','预热后','轮末','峰值','卸载后','受控峰值'],map(memory,models))}

{table(['模型','单会话轮末 MiB','四会话轮末 MiB','每增会话估计 MiB','旧版轮末 MiB'],[[short[m],fmt(pick(m,layout='w1c1'),'steady'),fmt(pick(m),'steady'),f"{(num(pick(m),'steady')-num(pick(m,layout='w1c1'),'steady'))/3:.2f}",fmt(baseline(m,'query'),'steady')] for m in top])}

增量为独立进程工作集差除以三，包含线程池与 GC 波动，不能替代硬预算。卸载后各原生进程受控字节均归零。BERT 与 MiniLM 重排额外预留 40.75–81.25 MiB。Encoders 的面板载荷为 81、108 或 216 MiB，在原 384 MiB 常量额度内。Jev 保持映射。低内存部署先用普通适配器，预热完整并发度后测进程峰值。

1. [单核剖析](profile/README.md) 显示 BGE 中文普通段落 Attention 从 24.492 降至 3.689 ms，FFN 上投影含激活从 17.817 降至 8.703 ms。保留 6×16 连续面板、尾块、快速 GELU、按头独立的分块 Softmax、残差与层归一化。BGE 末层只减少 CLS 不依赖的查询投影，完整 K/V 保留。MiniLM、E5、GTE 保留所有均值位置。
2. 五个 Encoders 在分词查表、并行投影与 Granite CLS 后，第二轮为适用的全局注意力增加 32 词元门槛，排除 MPNet 距离偏置及 Granite 局部层和末层。固定多语 E5 ID 的单核三轮短句中位时间为旧版 12.148、快速 7.982、PyTorch 11.431 ms；512 词元为 913.117、234.455、257.003 ms。长档两条截断后 ID 相同，不能视作独立长文档。[复测](encoders.md)。
3. [Jev 消融](encoder-checks/jev-ablation/README.md) 中整模型 FP32 面板额外 1,365 / 1,680 MiB，Qwen3 文档首轮加速约 27%，末轮回退约 10%。位级可逆的紧凑方案会拖慢 KaLM，输入维分块和 SIMD SiLU 也不稳定。未将这些方案带入生产。保留 Qwen3 末层末查询和单行处理，KaLM 继续全序列计算。两款模型对旧版的差距与波动同时列出，不作稳定加速承诺。

## 五、向量和索引

[分量与余弦](results/numeric.csv) 共 {sum(int(x['count']) for x in q):,} 次向量对比，含重复轮次、默认与快速路径及各参考。784 次显式 ID 序列核对全部相同。其余按实际词元计数、截断与结果比对，MiniLM、Jev 分词独立夹具另见专项报告。相同源精度旧版对新版最大分量差为 {num(worst,'maxAbs'):.3g}，最小余弦为 {min(num(x,'minCos') for x in native):.13f}。含外部参考的最大分量差为 {num(maxdiff,'maxAbs'):.3g}，位置为 `{maxdiff['second']}` 的 `{maxdiff['worst']}`，无同源超限样本。

MiniLM F16、Q8_0 相对 F32 的帮助中心最小余弦为 0.99999966、0.99955848，最大分量差分别约 0.000204、0.005759。跨精度使用事前独立门槛，不能据此判断混库可行。三种 GGUF 的同文件旧新版另按严格门槛复核。

{table(['模型','问题+文档','Recall@1','@5','@10','MRR@10','nDCG@10','前二平均分差'],[rankrow(x) for x in qa if x['pair']=='NN'])}

[检索明细](results/retrieval.csv) 含 OO、NO、ON、NN、NM 及长度、错误码、截断和分差小的样本。四个新旧组合及混排未改变平均指标。近边界样本见 [逐题记录](results/critical.csv)。[NFCorpus 分级验证](graded/README.md) 中 100 问对 1,000 篇文档，53 题含两个相关等级。MiniLM 的 Recall@10 为 0.260359、MRR@10 为 0.614357、指数 nDCG@10 为 0.362340，五种组合前十顺序一致。783 篇文档发生截断，19 题的相关文档全部被截断。无数值退化不等于召回已满足业务需求。

[旧版帮助中心](examples-check/README.md) 的 7,680 个分数与默认入口复跑一致。BM25、BGE、RRF 和错误码优先的首位命中为 13、14、14、16。独立 [中文下游测量](downstream/README.md) 的每查询平均耗时三轮中位数为编码 8.442 ms，精确排序 0.863 ms，BM25 0.091 ms，RRF 0.0067 ms，固定 IVF-Flat 0.288 ms。近似索引仅用于测量，未新增产品依赖，未用混合结果掩盖向量质量。

上线时核对 [空间定义与回滚步骤](MODELS.md) 和 [旧向量摘要](results/indexes.csv)。先将新查询指向只读旧库，保留旧编码器和独立追加分区。若出现首位变化、门槛失守或延迟不可接受，恢复旧查询路径，隔离追加分区。更换模型、权重、量化精度、角色前缀、池化或分块策略时先建独立库，再在相同问题上验证并切换。

[环境、逐轮范围、原始计时压缩包与命令](README.md) · [集成回归](VALIDATION.md)
"""
    Path('RESULTS.md').write_text(report,encoding='utf8')
if __name__=='__main__':
    if '--preview' not in sys.argv:check()
    build()
