# 第二十二轮向量 CPU 优化

六款单请求的吞吐中位数均提高，18 次新旧配对中新版快 16 次。多语 E5 四路查询三轮都更快，吞吐中位数提高 9.7%，P95 从 14.49 降至 13.69 ms，峰值工作集从 335 降至 317 MiB。单请求是否达到同期社区最快引擎的 1.2 倍，需看 [CommunityCpu 的社区配对](../../CommunityCpu/README.md)。

## 新旧配对

2026 年 12 月 27 日，Windows x64、i5-13600KF、逻辑核 0、2、4、6，.NET 11 Release JIT 关闭分层编译和 ReadyToRun。前版为上一轮的 `p2/new-jit`，对应 `92cdc29` 的向量代码。每个数对为前版 → 新版，吞吐单位为条/s。每列独立取三轮中位数。单请求的胜出轮数逐轮比较吞吐。

| 模型 | 单请求 | 新版更快 | 单请求 P95 ms | 四路查询 | 四路段落 |
|---|---:|---:|---:|---:|---:|
| 多语 E5 small | 156.37 → 214.08 | 2/3 | 12.82 → 7.07 | 371.64 → 407.68 | 33.66 → 34.85 |
| GTE small | 231.39 → 298.04 | 3/3 | 6.62 → 5.32 | 489.37 → 485.14 | 37.33 → 37.03 |
| 中文 BGE small | 305.76 → 345.61 | 3/3 | 4.82 → 4.24 | 504.53 → 542.02 | 105.12 → 107.22 |
| MiniLM L6 | 423.19 → 644.46 | 3/3 | 3.77 → 2.17 | 939.00 → 938.58 | 109.15 → 102.59 |
| 英文 BGE small | 176.98 → 241.87 | 2/3 | 8.23 → 6.10 | 385.93 → 375.93 | 41.67 → 45.01 |
| E5 small v2 | 257.40 → 286.10 | 3/3 | 5.24 → 4.90 | 431.42 → 423.12 | 38.12 → 40.99 |

工作站有共享负载。多语 E5 单请求首轮从 208.43 降到 169.02，后两轮从 153.88、156.37 提高到 214.08、222.70。单请求的峰值工作集增加约 0.3～2.0 MiB，MiniLM 的 CPU 毫秒/条从 5.47 增至 5.78。四路查询只有两款吞吐中位数提高，GTE、MiniLM 的 P95 分别从 10.44、6.03 升至 12.21、7.19 ms。四路段落中 MiniLM 吞吐下降 6.0%。[逐轮结果与向量摘要](rounds.csv) · [中位数、CPU、加载、首调和内存](medians.csv)

## 计算与验证

- 按输入和角色前缀估算词元上限。符合条件的 WordPiece 文本使用 128 行工作区，MiniLM 用 96 行，多语 E5 的短可打印 ASCII 文本用 128 行。保留分词器要求的完整 ID 缓冲，可能经规范化扩展的文本使用完整计划。每次结束按实际申请量清零。工作区曾经处理过长文本时仍可保有较大的数组。
- FP32/FMA 投影权重按 64 字节对齐并预取每个面板的前 4 KiB，投影目标在槽位余量足够时按缓存行对齐。FFN 偏置与 GELU 按八个分量原地计算。多语 E5 的短注意力以末尾四个键覆盖余数，保留逐项指数函数和双精度求和顺序。
- 同一请求内短暂复用线程池回调，每次参与计算都向原调度器申请空闲许可。等待下一段工作时已经释放许可和借用的缓冲。短序列打包注意力从 10 行起可按头并行。各次调用完整执行分词、推理、池化及归一化。
- 每轮 100 个 MLQA 问题或 32 个段落，按 1226～1228 的种子打乱。进程先后顺序为旧新、新旧、旧新，每一对独占计时锁。54 组配对的 4,176 条向量逐字节一致，含重复回放。另测六款各 35 条边界输入，覆盖特殊词元、组合字符、韩文、汉字、长度切换及截断拒绝。输入键、词元数、截断标记、维度与向量全相同。
- 四套生产程序集在 .NET 8～11 构建通过。Cpu.Tests 通过 54 组激活检查，Packed.Tests 通过 26,936 个投影位置及五款 Safetensors、三种 MiniLM GGUF 的检查。Families.Tests 和 Community.Tests 以 Auto/FMA 跑完九款模型质量、生命周期和异常测试。JevEmbed 的六组内核检查通过。

## 复现

按[向量基准](../README.md)准备权重和输入，从本仓库根目录使用 PowerShell 7。计时复用[上一轮脚本](../round21/measure.py)，边界检查使用逻辑核 8、10。以下命令使用一个新目录。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
$lab = "G:/community-cpu-1227"
$work = "$lab/reproduce22"
git worktree add --detach "$work/baseline" 92cdc29
dotnet build "$work/baseline/benchmarks/Embedding.Cpu" -c Release -m:2 -p:Candidate=true -o "$work/base"
dotnet build benchmarks/Embedding.Cpu -c Release -m:2 -p:Candidate=true -o "$work/new"
$pair = @("--base", "$work/base", "--new", "$work/new")
python -B benchmarks/Embedding.Cpu/round21/measure.py @pair --output "$work/formal" --lock "$lab/formal.lock" --indices 3 5 0 1 2 4
python -B benchmarks/Embedding.Cpu/round22/edges.py @pair --output "$work/edges"
```
