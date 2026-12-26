# BGE 中文单核阶段诊断

用于定位下一轮瓶颈。正式吞吐与尾延迟采用不含这些探针的构建。`original` 是当前源码里的普通 `Adapter`，`packed` 是 `PackedAdapter` 加 `AllowFp32Accumulation = true`。两者使用相同的原始 F32 Safetensors。此处不将当前普通适配器视为另一个 Git 版本。

## 复现条件

Windows x64，i5-13600KF，逻辑处理器 8，.NET 11 Release，禁用分层编译，一个 CPU 名额、一个在途请求。先运行 [prepare.py](../prepare.py) 生成模型与 MLQA 开发集，原始文件校验见[权重](../results/assets.json)和[文本](../results/corpus.json)。以下命令从仓库根目录执行。

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x100
$env:EMBED_LAB = 'G:/embed-lab'
$env:PROFILE_CPU_MASK = '100'
python benchmarks/Embedding.Cpu/profile/probe.py
```

[脚本](probe.py)将源码及源链接文件复制到 `artifacts/bert-probe-*`，只在副本插入测量语句。它核对注入位置，若源文件发生结构变化则停止。探针构建的原始输入摘要见 [sources.sha256](sources.sha256)。[驱动程序](Program.cs.in) 对查询、段落两种角色分别先跑 `warm-zh.json` 前 3 条。随后顺序取 `query-zh.json` 前 16 题和 `doc-zh.json` 前 8 段，数据键保留在 CSV 中。查询通过 `EmbeddingTextRole.Query` 添加指令，段落不加指令。总长度分别为 30–51 和 50–311 词元，均无截断。未使用向量或查询结果缓存。首次打包已在预热完成。

## 读取数据

[普通路径](original.csv)和[打包路径](packed.csv)中每行表示一次请求内相同形状的一个阶段，`calls` 为调用次数。`r,k,n` 对投影表示输入行数、输入宽度和输出宽度，对注意力表示查询长度、键长度和头宽，对分词和前缀表示批量 1 及 UTF-16 输入长度。末层仅计算一个 CLS 查询，仍保留完整的键和值。

- `wall_us` 累计墙钟微秒。`thread_cycles` 来自 Windows `QueryThreadCycleTime`，含调用探针的成本。变频期间不宜按标称 GHz 换算时间。`managed_B` 是执行线程的托管分配差额。`arena_B` 是整个复用工作区上限 11,569,152 字节，各阶段共用，不能相加。每个快速注意力执行线程另在栈上最多保留 6×512 个分数及 16×64 个尾块元素。
- `run_us` 记录本次完整同步调用。`dispatch_us` 为调用前至进入执行步的间隔，包括输入校验、提交、线程唤醒和准入等待。每条输入只计一次。`json_B` 为完整浮点向量写入 UTF-8 数组的字节数。`json` 在调用返回后使用 `Utf8JsonWriter` 单独测量，不含 HTTP、信封及网络。
- `lookup` 已包含在 `tokenizer`，`softmax` 已包含在 `attention`，`l2` 已包含在 `pool`。`gelu_bias` 已包含在 `ffn_up`，其余 `bias` 也在各自投影中。普通路径的 `softmax` 单独计时只覆盖多行 SIMD 路径里求最大值、指数和求和，最后一层的单行稠密注意力在父阶段内。快速路径的 `softmax` 包含归一化。微小阶段的绝对时间对插桩开销敏感。`empty` 是每条输入 64 次空探针合计。
- [汇总](summary.csv)先对同一输入、同一阶段的多个形状累加，再对输入求均值、中位数。计算密集阶段包含每次测量的函数调用和取样开销。表中记录为单轮开发样本的每请求均值，单位为毫秒。

| 阶段 | 普通查询 | 打包查询 | 普通段落 | 打包段落 |
|---|---:|---:|---:|---:|
| Q + K + V | 2.033 | 1.841 | 8.125 | 7.026 |
| Attention | 1.399 | 0.469 | 24.492 | 3.689 |
| 输出投影 | 0.595 | 0.518 | 2.332 | 1.928 |
| FFN 上投影含 GELU | 4.196 | 2.230 | 17.817 | 8.703 |
| 其中 GELU 和偏置 | 1.802 | 0.164 | 8.082 | 0.774 |
| FFN 下投影 | 2.182 | 2.026 | 9.769 | 7.636 |
| LayerNorm | 0.749 | 0.110 | 3.337 | 0.480 |
| 词元化 | 0.031 | 0.030 | 0.106 | 0.103 |
| 快照复制 | 0.001 | 0.004 | 0.002 | 0.004 |
| 向量数组 JSON | 0.071 | 0.072 | 0.062 | 0.072 |

长段落上注意力最先受益。打包后查询和段落的 FFN 两次投影成为主要成本。短查询均值中，快照复制的分配为 2,128 字节，单独写向量数组约分配 24 KiB。保留输出独立快照能保证会话复用和卸载后的可读性。

`real-*.csv` 是同目录中独立的语义及回退回归，口径和调用方式见 [bert.md](../bert.md)。
