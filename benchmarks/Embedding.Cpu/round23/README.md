# 第二十三轮向量 CPU 优化

MiniLM、GTE、多语 E5 和 E5 small v2 在四路查询的 12 次新旧配对中，吞吐均提高，P95 均降低。MiniLM 吞吐中位数提高 7.1%，GTE 提高 13.9%，多语 E5 提高 12.6%，E5 small v2 提高 12.2%。以上均与第 22 轮 Maomi 同机配对。与同期 ORT 和 OpenVINO 的比较见 [CommunityCpu](../../CommunityCpu/README.md)。

## 四路查询

每个进程同时运行四个独立会话，共享一份模型和四个 CPU 许可。表中为第 22 轮 → 本轮，每项独立取三轮中位数。计时包含分词、推理、池化、归一化和结果构造。

| 模型 | 吞吐，条/s | P95，ms | CPU，ms/条 | 峰值工作集，MiB |
|---|---:|---:|---:|---:|
| MiniLM L6 | 898.57 → 962.32 | 7.12 → 6.05 | 4.38 → 3.59 | 148 → 148 |
| GTE small | 447.20 → 509.40 | 13.28 → 10.95 | 8.44 → 7.34 | 193 → 193 |
| 多语 E5 small | 414.09 → 466.23 | 14.39 → 11.95 | 9.22 → 8.12 | 317 → 317 |
| E5 small v2 | 472.15 → 529.80 | 13.05 → 9.80 | 8.12 → 7.19 | 234 → 234 |

## 单请求与四路段落

多语 E5 单请求与 GTE 段落在首批出现回退，各补三轮反序配对，表中这两项取六轮中位数。其余项取三轮中位数。

| 模型 | 单请求，条/s | 单请求 P95，ms | 四路段落，条/s | 段落 P95，ms |
|---|---:|---:|---:|---:|
| MiniLM L6 | 605.93 → 719.04 | 2.66 → 1.87 | 103.24 → 106.70 | 55.47 → 63.67 |
| GTE small | 277.92 → 326.41 | 5.99 → 4.60 | 37.03 → 34.30 | 217.73 → 238.01 |
| 多语 E5 small | 275.02 → 269.20 | 5.03 → 5.54 | 26.94 → 29.96 | 337.00 → 284.83 |

多语 E5 单请求六轮中三轮更快，吞吐中位数下降 2.1%。MiniLM 的段落吞吐提高了 3.4%，P95 高出 8.20 ms。GTE 段落六轮中两轮更快，合并吞吐中位数下降 7.4%。其中前三轮从 27.40 降到 22.27 条/s，反序三轮从 39.64 降到 39.36 条/s。两批的基线差距超过 12 条/s，主机负载波动较大。

## 计算路径

- 在 [FP32 投影](../../../src/Maomi.LLM.Runtime.Embedding.Shared/PackedProjection.cs)中，16 个输出通道的一行权重占 64 字节。宽度至少 384 且有完整六行块时，首个六行块沿输入维度滚动预取后面第 32 行权重，预取地址限定在当前面板内。例如宽度 1536 的下投影，一个面板为 96 KiB，原来只预取面板起点的 4 KiB。后续六行块复用原有遍历顺序。每个输出分量仍依次进行相同的 FMA 累加。
- [辅助线程调度](../../../src/Maomi.LLM.Runtime.Embedding.Shared/BertHelpers.cs)在创建请求内的调度器时检查共享 CPU 许可。启用 FP32 FMA 且可用线程上限为 2～4 时，如果活跃计算占用的许可超过总额的一半，本次调度器拒绝追加辅助回调，由当前线程完成。这样可以减少短请求在其他会话切换时抢占临时空闲许可。空闲较多时继续按操作申请许可并复用回调。

## 复测与校验

2026 年 12 月 27 日，Windows x64、i5-13600KF、逻辑核 0、2、4、6，.NET 11 Release JIT，关闭分层编译和 ReadyToRun。旧版使用第二轮社区复测保留的 JIT 构建，对应 `1671465` 的向量实现。每对独占计时目录，在同机串行启动进程，每轮预热后回放 100 个 MLQA 问题或 32 个段落。前三轮顺序为旧新、新旧、旧新，语料依次使用 1226、1227、1228 洗牌。追加的 turn 3～5 使用相同输入顺序，将新旧进程的先后反转。吞吐按整轮墙钟，P95 按最近秩。工作站同时运行其他任务，短轮的 CPU 读数还受进程计时粒度影响。

- 36 组新旧配对共 2,784 个向量逐字节一致，含重复回放。每对同时校验输入键、词元数、截断标记和维度。[逐轮记录](rounds.csv)包含输入组、截断数和向量摘要。[中位数](medians.csv)列出加载、首次调用、P50、P95、CPU 和工作集。
- 六款模型的 210 个边界输入逐一复核，包含特殊词元、组合字符、截断及拒绝截断。新旧输入键、词元数、截断标记、维度和向量字节一致。
- Bert、MiniLM、Encoders、JevEmbed 在 .NET 8～11 构建通过。Packed.Tests 通过 26,936 个投影位置、五款 Safetensors 和三种 MiniLM GGUF 的检查。Cpu.Tests 的投影、激活、注意力和半精度解码检查通过。Families.Tests 和 Community.Tests 使用 Auto/FMA 跑完九款模型的质量、生命周期、异常与共享预算验证，Community.Tests 启用 packed。JevEmbed 通过六组内核检查。

## 复现

按[向量基准](../README.md)准备权重和输入，从仓库根目录使用 PowerShell 7，输出目录取新路径。Windows 上用 psutil 绑定计时核。追加复测在释放计时锁后间隔 1.2 秒，便于其他任务使用同一组核。边界检查和构建使用掩码 `0x300`。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
$lab = "G:/community-cpu-1227"
$work = "$lab/reproduce23"
git worktree add --detach "$work/old" 1671465
(Get-Process -Id $PID).ProcessorAffinity = 0x300
$flags = @("-c","Release","-f","net11.0","-m:2","-p:UseSharedCompilation=false","-p:Candidate=true","-p:IsPackable=false","-p:NuGetAudit=false")
dotnet build "$work/old/benchmarks/Embedding.Cpu" @flags -o "$work/base"
dotnet build benchmarks/Embedding.Cpu @flags -o "$work/new"
$pair = @("--base","$work/base","--new","$work/new")
$measure = "benchmarks/Embedding.Cpu/round21/measure.py"
$lock = "$lab/formal.lock"
python -B $measure @pair --lock $lock --output "$work/main" --workloads query4 query1 doc4 --indices 1 5 3
python -B $measure @pair --lock $lock --output "$work/extra" --workloads query4 --indices 4
python -B $measure @pair --lock $lock --output "$work/doc-check" --workloads doc4 --indices 5 --reverse
python -B $measure @pair --lock $lock --output "$work/single-check" --workloads query1 --indices 3 --reverse
python -B benchmarks/Embedding.Cpu/round22/edges.py @pair --output "$work/edges" --mask 300
```
