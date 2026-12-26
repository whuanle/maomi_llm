# 第五轮翻译 CPU 优化

以第四轮 r4final 为基线。四核八路混合长度的首要目标是降低最长组的 P95，争取下降 10%，并提高单位 CPU 时间的完整译文吞吐。检查两秒期限、SMALL-100 吞吐、四会话回退和每个生成词元。使用独立调优集，最终同源 CT2 三轮轮换与 devtest 验收。

## 测量边界

2026 年 12 月 26 日，工作树 `G:/maomi-translation`，分支 `codex/translation-cpu-20261223`，基于 `f081789` 后的[第四轮本地源码](../round4/README.md)。本轮选择在八路下已经有同源 CT2 结果的三款 F32 模型。其余模型、精度和 HTTP 的成绩见[历轮汇总](../RESULTS.md)。

- [Ubuntu 26.04 LTS，AMD Ryzen 7 8745H](amd/environment.json)，CPU 0、2、4、6，各取一个物理核的第一线程，掩码 85。各构建依次运行，系统还有后台服务。.NET 11.0.0 Linux x64 自包含宿主，Release JIT，关闭分层编译。进程报告支持 AVX2、FMA、AVX-VNNI 和 AVX-512。紧凑投影使用 AVX2 与 FMA。[托管 DLL 摘要](amd/builds.json) · [权重 SHA-256](amd/weights.json) · [转换回执](../reference/conversion/)
- 每个进程先用 10 条独立输入预热。FLORES-200 dev 英译中 100 句，五个长度组各 20 句，种子 20261223 加轮号。同轮按相同清单发出请求，三次轮换模型和五种配置的起始顺序。单候选贪心，上限 160 个生成词元，418M 首步强制目标语言标记。从原文进入驱动到整句返回，含等会话、分词、编码、自由生成、反分词。P99 每轮只有 100 个样本。
- [C# 驱动](../Runner/Program.cs)用 `BatchedAdapter` 加载一次，受控预算 8 GiB，四个计算许可。八客户端、八独立会话、每会话一个投影线程。原有同步入口各持有一个 Runtime。新增 `pool` 参数调用已有 `CreateInferenceRuntime`，四个专用线程共用就绪队列，最多八会话，单项操作上限 96 MiB。每句提交后等待完成，空出的会话立即补入下条请求。每句独立持有 KV、输出和取消状态。[多语示例](../../../src/Maomi.LLM.Runtime.Translation.M2M100/README.md) · [Marian 示例](../../../src/Maomi.LLM.Runtime.Translation.Marian/README.md)
- [CT2 4.9.3](../reference/converted_batch.py)的 CPU wheel 采用 F32。沿用之前的单实例四线程八行，八路闭环，整批返回，末批按实际数运行。另以 40 条调优输入复核三种组合。[后端日志](amd/ct2/)显示 CT2 选择 AVX2、DNNL，`packed: false`。按每批四行两实例各两线程、四行单实例四线程、八行单实例四线程的顺序，Marian 为 18.273、16.601、21.500 句/秒，SMALL 为 4.450、3.786、5.042，418M 为 2.748、2.378、3.279。三个模型均为八行最快。此前 [Intel Windows](../round3/backend.json) 使用 oneMKL。上游 [CPU 后端选择](https://github.com/OpenNMT/CTranslate2/blob/v4.9.3/src/cpu/backend.cc)与厂商和构建选项有关。倍率仅适用于这里的主机、接口和批次。

## 四核八路同源对照

五种配置、三款模型各三轮，4,500 次翻译全部成功。同轮按 ID 和顺序核对输入长度、生成 ID、译文、长度、停止状态，全部一致。原生只在独立[分词诊断](../encoder/source-ids.json)记录源 ID。每列分别取三轮中位数。[逐请求数据](amd/main/) · [复算表](rounds.csv) · [分组数据](lengths.csv)

| 模型 | 句/秒 | 三轮范围 | P50 / P95 / P99 毫秒 | CPU 毫秒/句 | 平均核数 | 峰值 MiB | 源字符/秒 | 生成词元/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Marian F32 原独立 | 16.471 | 15.810–16.493 | 443 / 835 / 892 | 156 | 2.51 | 427 | 2046 | 398 |
| Marian F32 新共享 | 25.966 | 24.917–26.749 | 271 / 507 / 554 | 148 | 3.84 | 446 | 3226 | 627 |
| Marian F32 CT2 | 23.062 | 22.986–23.097 | 348 / 428 / 428 | 173 | 4.00 | 394 | 2865 | 557 |
| SMALL-100 原独立 | 7.521 | 7.424–7.601 | 1012 / 1698 / 2152 | 418 | 3.15 | 1902 | 934 | 229 |
| SMALL-100 新共享 | 9.290 | 9.233–9.370 | 805 / 1400 / 1674 | 422 | 3.90 | 1842 | 1154 | 283 |
| SMALL-100 CT2 | 5.218 | 5.101–5.227 | 1544 / 1882 / 1882 | 766 | 4.00 | 1411 | 648 | 159 |
| M2M100-418M 原独立 | 4.424 | 4.397–4.485 | 1631 / 3143 / 3492 | 748 | 3.33 | 2765 | 550 | 140 |
| M2M100-418M 新共享 | 5.035 | 5.008–5.131 | 1417 / 2638 / 3171 | 773 | 3.90 | 2769 | 626 | 159 |
| M2M100-418M CT2 | 3.366 | 3.353–3.409 | 2371 / 2655 / 2655 | 1187 | 4.00 | 2039 | 418 | 106 |

相对独立 Runtime，Marian F32、SMALL-100、418M 吞吐提升 57.64%、23.52%、13.81%，整句 P95 分别下降 39.25%、17.57%、16.06%。最长组 P95 分别从 891、2,152、3,492 毫秒降到 546、1,674、3,171 毫秒，降幅 38.73%、22.22%、9.19%。前两款超过 10% 目标。每句 CPU 时间分别变化 −5.24%、+0.91%、+3.26%，仅 Marian 提高单位 CPU 时间的成功吞吐。

三款吞吐分别为同机 CT2 的 1.126、1.780、1.496 倍，每轮均领先。两款多语模型达到 1.2 倍挑战值，SMALL 超过 1.5 倍。Marian 的整句 P95 比 CT2 高 79 毫秒。418M 的 P95 相近，P99 高约 516 毫秒。原生进程峰值分别比 CT2 多约 53、431、730 MiB。各列取中位数，差值按未取整原数计算。

每轮 P95 均在两秒内的八路配置有 Marian 和 SMALL。新版两者每轮 100 句均按时，旧版 SMALL 按时 99、98、98 句。418M 旧版按时 75、71、74 句，新版 82、83、82 句，CT2 为 12、20、20 句。按时交付数除以整轮时间，三者中位数为 3.318、4.157、0.671 句/秒。CT2 在批内集中交付，同批多条请求可能一起越过时限。此处统计短时闭环请求，稳定到达率与 Web 容量需分别测量。

### 调度和投影各贡献多少

| 配置 | Marian F32 句/秒 | SMALL-100 句/秒 | 418M 句/秒 |
| --- | ---: | ---: | ---: |
| `r4final`，原库及独立 Runtime | 16.471 | 7.521 | 4.424 |
| `r5oldpool`，原库配共享 Runtime | 26.946 | 9.046 | 5.044 |
| `r5pool`，增加唤醒计数预检 | 25.646 | 9.269 | 5.001 |
| `r5final`，再调整多语投影 | 25.966 | 9.290 | 5.035 |

主要收益来自四个专用线程直接取就绪任务。`r5oldpool` 复用第四轮原始运行库和模型 DLL，仅换驱动。在同一共享配置上，最终版相对旧库变化 −3.64%、+2.70%、−0.18%。Marian 用旧库共享调度更快。`r5pool` 与最终版的 Marian 算法相同，两版差异体现了调度波动。多语两版对照中，增加四列归约后 SMALL 与 418M 各三轮吞吐都略高，中位数仅提高 0.23%、0.69%。调优结果同向，幅度仍接近运行波动。

| 原生独立 → 最终共享 | 加载毫秒 | 第一整句毫秒 | 100 句累计托管分配 MiB | 受控预算峰值 MiB |
| --- | ---: | ---: | ---: | ---: |
| Marian | 95 → 96 | 300 → 289 | 220 → 326 | 600 → 601 |
| SMALL | 967 → 961 | 643 → 640 | 261 → 356 | 2,123 → 2,123 |
| 418M | 495 → 497 | 927 → 918 | 1,047 → 1,136 | 3,364 → 3,366 |

CT2 的加载中位数为 191、544、766 毫秒，首次调用为八句一批，分别为 351、1,406、2,247 毫秒。各原生进程释放模型后预算归零。累计分配包括反复生成的短寿命对象，受控预算含预留空间，进程峰值来自操作系统。`queueP95` 在原生仅计算等待会话的时间，`serviceP95` 按每条请求减去等待后再排序，包含 Runtime 内排队。

## 单路和并发复查

使用独立调优集 40 句。下表为旧版独立 → 新版共享，速度单位为句/秒，括号内为整句 P95 毫秒。八客户端四会话轮换三次，其他各一次。单路使用四个投影线程，其他配置每会话一个。32 路只包含一小段突发和收尾。

| 模型 | 单路单会话 | 八路四会话 | 32 路八会话 |
| --- | ---: | ---: | ---: |
| Marian F32 | 6.473 (358) → 6.450 (374) | 11.879 (836) → 12.830 (854) | 14.187 (2134) → 21.381 (1326) |
| SMALL-100 | 3.312 (546) → 3.338 (497) | 6.143 (1590) → 5.943 (1639) | 7.223 (4615) → 8.656 (3722) |
| 418M | 1.901 (862) → 1.887 (865) | 3.044 (3328) → 2.876 (3457) | 4.273 (7854) → 4.735 (7068) |

单路吞吐均在 1% 以内波动。四会话时，活跃请求数至多等于四个许可，整步合批门槛无法触发。三款的等待会话 P95 分别从 389、795、1,747 升至 441、856、1,838 毫秒。两款多语模型的四会话吞吐均回落。八会话的基准结果适用于显式共享池。Web 入口的 SMALL-100 使用四会话 PackedAdapter。[逐轮记录](amd/scale/)

## 长文和流式交付

沿用[长文驱动](../round4/Documents/Program.cs)，源文与句界由清单提供。每篇 32 句，逐句独立翻译，段落内按下标回填，从全文切分起计时到拼接完成。两版都使用同一个 Runtime 和八个会话。旧版为八个普通工作线程，新版为四个专用线程，均限制四个 CPU 许可。这里的旧版与主表的独立 Runtime 口径不同。

[三轮交替](amd/documents/)总耗时中位数 5.997 → 4.542 秒，下降 24.3%。三篇各自的中位数为 2,379 → 1,792、1,838 → 1,380、1,846 → 1,337 毫秒。两版共 576 个分句的顺序、生成 ID、结束状态和拼接译文一致。每个事件核对了最终输出的对应 ID。每版合计 288 句，首个词元 ID 的观测时间中位数从 53.22 降至 44.53 毫秒，相邻词元间隔从 17.98 降至 12.01 毫秒，完整译文从 421.59 降至 311.55 毫秒。流式事件给出十进制 ID，包含 EOS。完整可显示文本由任务完成时提供。

## 逐词元诊断与内核

[诊断驱动](probe.py)在独立源码副本插桩。Windows i5-13600KF 固定逻辑 CPU 8–11，覆盖两个物理核及其超线程，系统同时运行其他作业。仅用于观察执行行为。每版 40 条调优输入的每个词元均与固定输出匹配。[每步记录与分组](probe/)

| 模型 | 生成步数 | 旧库共享 → 新版共享的满信号量异常 | 平均调度片段/词元，旧库共享 → 新版共享 | 新版解码 / 词表毫秒 |
| --- | ---: | ---: | ---: | ---: |
| Marian | 995 | 55,401 → 1 | 55.76 → 275.84 | 7.84 / 4.79 |
| SMALL | 1,234 | 63,788 → 2 | 55.78 → 307.66 | 9.73 / 14.24 |
| 418M | 1,307 | 129,532 → 0 | 99.20 → 247.86 | 37.36 / 14.41 |

[通用唤醒](../../../src/Maomi.LLM.Runtime/Inference/InferenceRuntime.cs)在计数已满时跳过 Release，保留并发竞争下的异常处理。异常数由进程的 FirstChanceException 统计，包含预热，观察本身也给抛出异常的路径增加工作量。旧版频繁抛出异常，新版在等同组其他行发布时会更频繁地重新进入队列。418M 从第 33 个词元起平均每词元有 433 个片段，仍有削减空转的空间。`waitMs` 仅覆盖进入 CpuScheduler 的时间。共享调度把部分等待移到了就绪队列。`decoderMs` 和 `vocabMs` 同一组的各行会重复记录墙钟，组间也有重叠。418M 的 40 个首步为强制语言标记，词表组宽为零。

[多语投影](../../../src/Maomi.LLM.Runtime.Translation.M2M100/CompactDecoderProjection.Vocabulary.cs)将两行和三行的四列输出转置后并行计算，逐列保持 lane 0 到 7 的累加顺序。单行沿用原实现。AVX2 的三行分支仍有寄存器溢出到栈上的读写。[矩阵测试](Projection/Program.cs)在 Windows CPU 8 使用真实 SMALL-100 的第一层 fc1、fc2 与共享词表，固定随机激活。每轮取七次中位数，再取三轮中位数。两版八种形状的 SHA-256 完全一致。三行 fc1 为 0.318 → 0.308 毫秒，两行 fc2 为 0.303 → 0.240 毫秒，三行词表为 14.650 → 14.711 毫秒，六行词表为 24.786 → 24.402 毫秒。[原始数据](matrices/)

### 调优时放弃的实现

- [提前提交词表](early.patch)让解码组负责人直接提交多行。Windows 40 句的 Marian 23.64 → 22.60、SMALL 9.03 → 8.90、418M 4.56 → 4.63 句/秒。[等待凑齐六行](group.patch)的 418M 降至 4.29。
- [释放许可后短等](wait.patch)在 AMD 上的 418M 从 4.216 降到 4.151 句/秒。[协作分摊前馈层](coop.patch)得到 4.183。加上共享池的协作版 `r5assist` 得到 4.659，组合版 `r5combined` 为 4.715。调优集每项各一次。[AMD 调优记录](amd/pilot/)
- [等待时协助词表](help.patch)在 16 句效率核筛选中三款均退化。[Windows 初筛](pilot/)、[效率核筛选](screen/)和[二次复查](compare/)保留全部异常轮。当时其他进程也在使用性能核，最低一轮 Marian 仅平均占用 0.21 核。这些数值排除在正式速度表外。

## 翻译质量和回归

Windows 使用与 AMD 测速相同的新版托管 DLL，逐行核对第四轮同系统的原生自由生成结果。FLORES-200 devtest 共 5,060 条，输出词元、译文、输入与输出长度、停止状态一致。5,054 条成功，原有六条超限均按空译文计分。SacreBLEU 2.5.1，中文目标使用 zh，英文使用 13a，chrF 字符六阶、β=2。[评分逻辑](../reference/score.py) · [留出集报告及签名](quality/)

| 模型与方向 | 成功 | BLEU | chrF | 超限行号 |
| --- | ---: | ---: | ---: | --- |
| Marian F32 英译中 | 1012 | 31.841 | 28.548 | 无 |
| SMALL-100 英译中 | 1011 | 27.139 | 25.026 | 465 |
| SMALL-100 中译英 | 1011 | 19.976 | 50.043 | 83 |
| 418M 英译中 | 1009 | 27.193 | 25.083 | 4、273、361 |
| 418M 中译英 | 1011 | 19.181 | 49.910 | 341 |

[中英文示例](example.txt)用两版包各跑了一遍，结果相同。两个多语模型都把 `Keep the receipt.` 译成“保持接收。”，418M 还把“已经发货”译为 `has been delivered`。第四轮也出现了这两处错误。CT2 的逐词元比对范围为本轮 dev 主测及 tune 配置复查。

[Runtime 测试和多语内核回归](tests.txt)包括 291 项 Runtime 测试、并行分片和工作区上界。[本地包消费记录](consumer.txt)覆盖 .NET 8 至 11 和 .NET 11 禁用 FMA、禁用 AVX2 路径。新增[共享调度用例](../encoder/Consumer.cs.in)在 .NET 11 上用四个专用线程和八会话，对三款模型逐行比较串行参考。第 2 个生成 ID 后取消其中一行，检查 KV 回滚、同会话重试、其余用户隔离和预算释放。该用例限制两个逻辑 CPU，只检查功能。

## 复算与重测

已复算 105 份速度报告中的 6,900 次翻译，另验收长文和 devtest。中英文下载页、翻译专文、性能及复算附录共八页，核对 41 个链接、两份 75 行 CSV、图表加载和 390 像素宽视图。

在工作树根目录执行以下命令复算本目录的结果。`verify.py` 复用第四轮的随机排列、输出和分位数检查，另核对权重、托管 DLL、运行配置、各组长度、文档拼接和留出集。Python 环境见[参考实现](../reference/README.md)。重新测速使用空的实验目录和独立的结果副本，已有文件会被复用。

```powershell
$bench = 'benchmarks/Translation.Cpu'
$refPython = 'G:/mt-lab/ref/venv/Scripts/python.exe'
& $refPython -X utf8 -B "$bench/round5/verify.py"
python -B "$bench/round5/probe.py" --verify
```

在第五轮源码副本保留所有新增文件，应用 [baseline.patch](baseline.patch) 得到第四轮生产代码及 Runner。分别构建各版本，将下列命令中的版本名替换为对应目录名。

```powershell
dotnet build "$bench/Runner" -c Release --artifacts-path G:/mt-lab/r5final -p:PackedM2M=true -p:PackedMarian=true -p:BatchedMarian=true -p:BatchedM2M=true -p:NuGetAudit=false
dotnet publish "$bench/Runner" -c Release -f net11.0 -r linux-x64 --self-contained true -o G:/mt-lab/r5host -p:NuGetAudit=false
dotnet build "$bench/round4/Documents" -c Release --artifacts-path G:/mt-lab/r5doc-r5final -p:RunnerDir=G:/mt-lab/r5final/bin/Runner/release -p:NuGetAudit=false
```

1. `r4final` 与 `r5final` 分别来自第四、五轮。消融版本各从新的第四轮副本开始。`r5pool` 应用 [pool.patch](pool.patch)，`r5reduce` 应用 [sum.patch](sum.patch)，`r5coop` 和 `r5wait` 分别应用对应的单项补丁。早期候选 `r5early`、`r5group` 和 `r5help` 同理。早期共享驱动默认 `pool`，最终驱动显式传 `pool` 并补充了池初始化失败后的清理。
2. Linux 在私有目录放置 [linux.py](linux.py)、[supplement.py](supplement.py) 与 `reference` 下的 `data`、`conversion`、`ct2.py`、`corpus.py`、`converted_cpu.py`、`converted_batch.py`、`batch_ct2.py`、`hf_cpu.py`。使用 [环境清单](amd/environment.json)中的 Python 包，独立安装目录为 `env`。按 `linux.py` 的 `MODELS` 路径放原生权重，另放 `opus-mt-en-zh` 的源和目标 spm、`m2m100-418m/sentencepiece.bpe.model` 及三个 CT2 的 `*-float32` 目录。
3. 将自包含发布产物作为 `release`，各版本同名目录放相应 `bin/Runner/release` 下的 `Runner.dll` 与 `Maomi.*.dll`。以 `r5pool` 为底，`r5oldpool` 换成 `r4final` 的所有 Maomi DLL，`r5combined` 和 `r5assist` 分别只换成 `r5reduce` 和 `r5coop` 的两个翻译模型 DLL。两个版本的长文程序分别复制为 `r4final.Documents.dll` 和 `r5final.Documents.dll`。驱动在临时目录使用同一自包含宿主加载对应长文程序集。
4. Linux 顺序执行以下命令。取回 `results` 目录内容到本轮 `amd`。预热和完整文档单独计时。新构建路径、编译器或源码说明变化会改变摘要，复算时使用对应构建的回执。

```bash
python3.12 -B linux.py pilot --split tune --rounds 1 --models small100 m2m100 --versions r4final r5reduce r5coop r5pool r5wait
python3.12 -B linux.py pilot --split tune --rounds 1 --versions r4final r5oldpool r5pool r5combined r5assist
python3.12 -B linux.py main
python3.12 -B supplement.py
```

Windows 同机验收可顺序运行下列命令。质量进程与其他作业共用主机，性能表只取 Linux 结果。测试项目的启动参数沿用[第四轮](../round4/README.md)的 `--parallel`、`--workspace`、`--suite all --fixtures tests/fixtures`，分别使用独立构建目录 `r5tests` 和 `r5runtime`。

```powershell
python -B "$bench/round5/quality.py" marian-f32 --mask 3840
python -B "$bench/round5/quality.py" small100 --mask 3840
python -B "$bench/round5/quality.py" m2m100 --direction en-zh --mask 61440
python -B "$bench/round5/quality.py" m2m100 --direction zh-en --mask 983040
python -B "$bench/round5/probe.py" --mask 3840
dotnet build "$bench/round5/Projection" -c Release --artifacts-path G:/mt-lab/r5micro -p:NuGetAudit=false
python -B "$bench/round5/projection.py" r4final r5reduce
python -B "$bench/encoder/consume.py" G:/mt-lab/r5packages G:/models/maomi-bench --batch-m2m
```
