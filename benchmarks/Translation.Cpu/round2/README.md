# 第二轮翻译 CPU 优化

基线为独立工作树 `G:/maomi-translation` 的 `f081789`。复用上一轮冻结的[语料](../reference/README.md)和[对照规则](../README.md)。

## 实验计划

- [x] 使用同一 Runner 编译上一轮的紧凑权重布局，固定 CPU 0、2、4、6，八会话、四个计算许可，独立预热 10 句后跑 40 条调优输入。
- [x] 在 M2M100 包为 SMALL-100 和 418M 试验共享词表投影。复用 Marian 的有界队列，保持 FMA 累加顺序，核对每行输出、取消、回退和受控内存。八会话目标为比同配置基线快 20%，同时降低整句 P95。
- [x] 用固定四核、八路不同输入轮换三次，核对 dev100 生成 ID、文本、停止状态、CPU 和峰值内存。额外检查单路及四会话配置。
- [x] 比较 QingYi 固定行内核与现有路径，保留通过逐句回归且有稳定收益的候选。
- [x] 对原六篇文档测分句边界，记录耗时、译文差异及字段完整性。

## 共享词表投影

2026 年 12 月 26 日，Windows 11 x64、Core i5-13600KF、.NET 11 Release JIT，禁用分层编译，AVX2 和 FMA 可用。真实 SMALL-100 原始 F32 与 M2M100-418M 导出 F32，版本见[权重清单](../encoder/weights.json)。本轮采用本机独立进程的公开 C# 入口。作用范围为模型包的可选适配器。旧版服务和 AMD 数据见[上一轮报告](../RESULTS.md)。

### 为什么在词表层合批

两款模型的输出词表都有 128,112 行，每行 1,024 个权重。贪心解码每生成一个自由词元就要扫描一次紧凑副本，逻辑读量约 250.46 MiB。原版的短句诊断中，SMALL-100 的词表占 59.2%，418M 占 34.4%。418M 有 12 层解码器，SMALL-100 有 3 层，相同的词表提速对前者整句耗时影响较小。

1. [模型适配器](../../../src/Maomi.LLM.Runtime.Translation.M2M100/M2M100Adapter.cs)显式注册 `BatchedAdapter`，加载时沿用 `PackedAdapter` 的逐权重可逆性检查，AVX2 和 FMA 同时可用才预留紧凑矩阵。共享词表不可逆时回退到原映射。
2. [队列](../../../src/ModelKernels/VocabularyBatch.cs)从 Marian 的投影实现中提取，由两个模型包分别编译。一个加载实例至多一批 8 行在算、8 行等待。模型只复制独立请求最后一层的隐藏向量。下一次取得 CPU 许可时处理已就绪的行。只有一个解码器活跃或等待队列满时直接走该请求的投影。
3. [专用内核](../../../src/Maomi.LLM.Runtime.Translation.M2M100/CompactDecoderProjection.Vocabulary.cs)以 1,024 列为任务，每四列交错读取，按三行、两行、单行依次处理。三行时每次展开八个权重，分别与三个请求的向量做 FMA。每行的累加和水平归约顺序与单行一致。最后 112 列完整参与选词，Marian 的末列 padding 仍排除。
4. [解码程序](../../../src/Maomi.LLM.Runtime.Translation.M2M100/M2M100TranslationProgram.cs)在等待期间保留请求自身的 K/V、位置和生成列表，恢复时直接取选词结果。强制语言标记和强制 EOS 走原路径。参与者中止时其余行独立重试，单行非有限值只使该行回放。取消后立即清空并释放该行的原始数组，协作者继续读取已复制的行。

### 调优与正式比较

[40 句调优集](pilot/)固定四核、八会话。原紧凑单行、两行内核、增加三行内核的 SMALL-100 吞吐分别为 4.690、6.782、7.345 句/秒，418M 分别为 2.613、3.336、3.488。每款每种布局各一次，选用三行加尾部处理。早期文件名中的 b2 是 Runner 传给 QingYi 的参数，两个 M2M100 配置均为固定贪心，正式命令写明 b1。

正式英译中使用独立 FLORES-200 dev100，随机种子 20261223 加轮号，每轮打乱输入。每个 C# 版本保持八会话、每会话一个投影线程、四个共享计算许可。原生版本逐轮交换顺序。独立 CT2 4.9.3 使用[调优选出的组合](../reference/converted-batched/selection.json)，F32、一实例四线程、最多八行。三方以同一把锁在相同核上分时执行。每个进程独立预热，加载与首句另计。其他逻辑核上有本地构建和回归任务，可能影响共享带宽。P99 每轮只有 100 条。各列分别取三轮中位数。

| 模型和路径 | 句/秒 | 三轮范围 | P50 / P95 / P99 ms | 每句 CPU ms | 占用核 | 进程峰值 MiB | 源字符/秒 | 生成词元/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMALL-100 Packed | 4.929 | 4.808–5.293 | 1478 / 2536 / 2926 | 752 | 3.83 | 1774 | 612 | 150 |
| SMALL-100 Batched | 7.606 | 7.571–7.650 | 991 / 1685 / 2042 | 508 | 3.85 | 1784 | 945 | 232 |
| SMALL-100 CT2 | 8.785 | 8.785–9.007 | 874 / 1098 / 1098 | 443 | 3.94 | 2179 | 1092 | 268 |
| 418M Packed | 2.970 | 2.957–3.021 | 2449 / 4434 / 5198 | 1296 | 3.86 | 2684 | 369 | 94 |
| 418M Batched | 3.610 | 3.457–3.677 | 1971 / 3648 / 4504 | 1060 | 3.85 | 2681 | 448 | 114 |
| 418M CT2 | 4.761 | 4.313–4.772 | 1685 / 2037 / 2037 | 823 | 3.92 | 3380 | 592 | 150 |

两个原生配置与 CT2 共 18 轮，1,800 次均正常完成。按每款每轮的输入顺序核对 600 个对应位置，生成 ID、译文、源词元数、生成长度和停止状态相同。原生吞吐分别是同会话单行的 1.543 和 1.215 倍，达到本轮 1.2 倍目标。相对本次 CT2 多行分别为 0.866 和 0.758 倍，仍有差距。SMALL-100 三轮 P95 均在 2 秒内，418M 三轮均超出。这个结论适用于本次八会话闭环，HTTP 入口仍使用四个独立的紧凑会话。

- 受控预算相对紧凑布局每模型增加 4,136,448 字节，每请求增加 4,608 字节。100 请求累计托管分配的中位数，SMALL-100 从 169.1 增至 223.2 MiB，418M 从 677.7 增至 690.8 MiB。约束等待行反复让出执行片段的成本值得继续研究。
- 加载和首次调用的中位数分别从 1,067 / 974 变为 1,058 / 986 ms，418M 从 557 / 1,388 变为 564 / 1,494 ms。每次释放后受控预算均为零。
- [单路和四会话复测](scale/)为 40 句单轮。SMALL-100 单路 3.610 → 3.485，八路四会话 5.052 → 6.064。418M 单路 2.018 → 2.008，八路四会话 2.922 → 2.925。单会话可直接选用紧凑单行路径。
- 三轮计时结束后，复审发现取消时原数组会被已领取行的请求引用保留到发布。最终版清零后立即解除数组引用，新增取消所有权回归。三轮对应 `r2packed` / `r2batch`，四会话、单路、留出集和包消费使用修正后的源码。各次构建用独立目录，见 JSON 的 `adapter`、`runner`、`assembly`。

[原生逐请求记录](native/) · [独立 CT2 逐请求记录](ct2/dev/) · [92 轮、6,200 个请求位置](rounds.csv) · [NuGet 消费和回退](consumer.txt)

### 质量与隔离

FLORES-200 devtest 每个方向各 1,012 对。使用 [SacreBLEU 评分器](../reference/score.py)，简中 zh，英文 13a，超限按空字符串计入。与[上一轮紧凑路径](../encoder/quality/)逐项比对公开输出。公开接口返回源长度和生成 ID，源分词 ID 的检查见[上一轮分词记录](../encoder/source-ids.json)。质量进程使用 CPU 0、2、4、6 和 8、10、12、14，可同时运行，时间仅供诊断。

| 模型 | 方向 | 完整成功 | BLEU | chrF | 原有超限行号 |
| --- | --- | ---: | ---: | ---: | --- |
| [SMALL-100](quality/small100.en-zh.audit.json) | en-zh | 1011/1012 | 27.139 | 25.026 | 465 |
| [SMALL-100](quality/small100.zh-en.audit.json) | zh-en | 1011/1012 | 19.976 | 50.043 | 83 |
| [M2M100-418M](quality/m2m100.en-zh.audit.json) | en-zh | 1009/1012 | 27.193 | 25.083 | 4、273、361 |
| [M2M100-418M](quality/m2m100.zh-en.audit.json) | zh-en | 1011/1012 | 19.181 | 49.910 | 341 |

全部 4,048 个对应位置的生成 ID、译文、源长度、输出长度、停止标志和状态相同。4,042 条正常完成，6 条达到上限。四组评分与上一轮逐项相同。

[包消费](consumer.txt)覆盖 .NET 8、9、10、11，包含两个不同语言方向的并发回放、强制 EOS 和取消后重用。.NET 11 补测禁用 FMA、禁用 AVX2、预算少一个字节和同时首次加载。单独的[专用投影测试](../../../tests/Maomi.LLM.M2M100.Tests/PackedProjectionTests.cs)覆盖一至八行、符号零、次正规数、最后一列、非有限值和取消行释放。Runtime 的 translation 套件 9 项通过，包含 Marian 并列次序和末列 padding。中英文档和包 README 中的同一份代码用本地包在两个模型上运行。八个站点页面、33 个链接、两份 18 行下载数据和 390 像素宽视图通过检查。

## 未采用的实验

- [QingYi VNNI 投影](vnni.patch)将单双行分派移出字循环。40 句调优集单路英中从 18.236 降到 17.648 句/秒，八路从 46.514 升至 49.379。中英单路从 13.865 升至 13.940，八路从 36.815 升至 37.584。三轮波动较大，未采用。
- [QingYi 搜索](prune.patch)为第二个父候选计算分数上界，跳过无法进入前两项和两个存活候选的归一化，同时直接使用合批 logits。调优集另有叠加 VNNI 的构建。开发集独立比较搜索候选和原版，三轮英中单路中位从 15.979 降到 15.379，八路从 44.430 降到 42.119。中英单路从 14.593 变成 14.549，八路从 40.459 提到 41.881。各轮译文、计数、停止状态相同，公开接口没有生成 ID。同期其他逻辑核运行留出集，四核吞吐受共享带宽影响。已撤回生产变更，保留[逐请求记录](qingyi/)。
- [六篇长文](documents/README.md)轮换测试原句、旧强切和分句候选。候选修复一处单位断裂，英中 BLEU 从旧强切的 34.188 降至 34.041，整句为 34.415。双核总耗时中位数分别为 26.680、26.696、27.019 秒。保留原句边界。

## 复现

从仓库根目录运行。依赖上一轮的权重目录、冻结输入和 CT2 转换回执。使用 [verify.py](verify.py) 直接复算现有记录，含未成功请求。完整重跑使用独立实验副本和新的输出目录，已有的逐请求文件会被复用。下面的命令使用最终源码，主对照写入 `round2/replay`，与本次修复取消引用前的 [native](native/) 区分。

```powershell
$bench = 'benchmarks/Translation.Cpu'
$refPython = 'G:/mt-lab/ref/venv/Scripts/python.exe'
& $refPython -X utf8 -B "$bench/round2/verify.py"
& $refPython -X utf8 -B "$bench/round2/documents/audit.py" "$bench/round2/documents"
dotnet build "$bench/Runner" -c Release --artifacts-path G:/mt-lab/r2control -p:PackedM2M=true -p:PackedMarian=true -p:BatchedMarian=true -p:NuGetAudit=false
dotnet build "$bench/Runner" -c Release --artifacts-path G:/mt-lab/r2final -p:PackedM2M=true -p:PackedMarian=true -p:BatchedMarian=true -p:BatchedM2M=true -p:NuGetAudit=false
python -B "$bench/run.py" --versions r2control r2final --models small100 m2m100 --beam 1 --clients 8 --workers 8 --rounds 3 --output round2/replay
python -B "$bench/run.py" --versions r2control r2final --models small100 m2m100 --beam 1 --split tune --clients 1 8 --workers 4 --rounds 1 --output round2/scale
& $refPython -X utf8 -B "$bench/round2/series.py" ct2
python -B "$bench/round2/series.py" small100 --mask 85
python -B "$bench/round2/series.py" m2m100 --mask 21760
python -B "$bench/encoder/consume.py" G:/mt-lab/r2packages G:/models/maomi-bench --batch-m2m
```

历史候选仅用于独立诊断副本。复原计时版时，对当前源码应用 [timed-queue.patch](timed-queue.patch)，分别按上面的两个 Runner 命令构建到 `r2packed` 和 `r2batch`，主对照使用这两个版本名。另加 [pairs-only.patch](pairs-only.patch) 可构建仅两行复用的 `r2v1`。调优集使用 `--split tune --rounds 1 --clients 8 --workers 8`。编译 `benchmarks/Translation.Cpu/Batch` 到 `r2base`、`r2vnni`、`r2search`、`r2prune` 分别对应原版、投影补丁、两项补丁和单独的搜索补丁。使用 [series.py](series.py) 的 `qingyi` 子命令复现调优轮，追加 `--split dev --versions r2base r2prune` 复现开发集。所有 4 份候选补丁均可在独立副本上用 `git apply --check` 校验。
