# 第四轮 · PP-OCRv4 FP32 跨层压紧和解码内存复用

2026-12-22，Windows 11 26300，i5-13600KF，.NET 11.0.100，AVX2/FMA，固定四个物理性能核（逻辑 2、4、6、8）。[第三轮](../recognition/README.md)的专包为配对基线。两个版本在这一轮重新编译或复用归档的同版本构建，并交替复测。仅代表这台机器。没有改权重、字典、输入分辨率、检测阈值、宽行适配、CTC 折叠规则或 CPU 预算。

[逐轮结果](rounds.csv) · [31,500 条耗时](samples.csv) · [宽度分组](width.csv) · [调优与消融](trials.csv) · [精度](quality.json) · [概率基准哈希](../recognition/probabilities.csv) · [填充边界哈希](boundaries.csv)

## 不同工作量的结果

沿用[冻结清单](../data/README.md)的 1,000 行、100 页。调优和预热样本分离。各组单独启动进程，每组连续测完整工作量，按种子 20261222、20261223、20261224 打乱。各引擎同轮顺序相同，串行交替执行。表中每列各取三轮中位数。四核同时处理四个输入，每个单线程、batch=1，单核固定 CPU 2。固定四核版本均关闭 ReadyToRun、分层编译，生产 Web 保持默认 ReadyToRun。单次墙钟延迟包含与其他在途任务竞争的时间，CPU 毫秒由整个进程的 CPU 时间除以成功次数得到。

|工作量|第三轮|第四轮|OpenVINO 2026.5.1|ONNX Runtime 1.32.0|
|---|---:|---:|---:|---:|
|单核裁剪到文字，行/s|100.20|102.56|未测|未测|
|四核张量到完整概率，行/s|382.18|400.36|344.73|236.38|
|四核裁剪到文字，行/s|399.23|413.65|334.18|233.84|
|裁剪 CPU ms/行|9.72|9.39|11.78|16.80|
|裁剪 P95 ms|11.34|11.18|12.17|17.55|
|四核文件到文字，页/s|12.82|13.39|9.80|6.90|
|整页 CPU ms/页|296.41|282.97|384.06|542.03|
|整页 P95 ms|869.90|842.59|1,146.19|1,642.38|
|整页峰值工作集 MiB|719.27|727.27|556.84|531.36|

四核裁剪三轮 412.19、413.65、414.25 行/s，相比同轮旧版快 3.6%，比 OV 快 23.8%。单核提升 2.4%，P95 从 11.69 增至 11.75 ms。整页 13.39、12.88、13.43 页/s，较旧版快 4.4%，比 OV 快 36.7%。四核整页各轮的平均分段再取中位数，识别 264.11 → 252.59 ms，检测 28.94 → 28.78 ms，裁剪 0.18 → 0.19 ms，解码 6.21 → 6.27 ms，读文件 1.08 → 0.25 ms。文件缓存和并行页面的工作量分布会影响墙钟。首次整页耗时由 659.75 增至 684.62 ms。此处三引擎均使用原有分配式解码。

纯网络完整概率 403.76、376.83、400.36 行/s，较本轮旧版快 4.8%，比 OV 高 16.1%。第二轮次的新版平均占用 3.69 核，低于其余两轮，墙钟吞吐低于旧版的 382.18，未剔除这次结果。纯网络与裁剪比较使用不同入口。纯网络从预处理后的张量开始，产出 40 × 6,625 个概率，裁剪包含图像预处理且最终只取文字和逐字分数。OV/ORT 的纯网络使用各自 Python 绑定，裁剪与整页共用 .NET 图片处理和后处理。Paddle Inference 2.6.2 的历史纯识别数据见[首轮参考](../reference/README.md)，本轮复测较快的两个参考实现。

## 保留与舍弃的优化

1. **空间点卷积**。在独立副本上保留 6 像素 × 16 输出的运算次序，测试 64 字节对齐面板、固定通道寻址、1/2/4 次循环展开、48 像素分块与非对齐版本。单核 95 行调优中位数 95.65 → 96.50 行/s。四核 1,000 行三轮配对，双次展开 403.51 → 406.90，CPU 9.72 → 9.67 ms/行，增加 48 像素分块反降到 398.06。收益不足 1%，未引入常驻钉住数组和另一套大通道矩阵乘内核。私有构建见 [point_trials.py](../point_trials.py)。
2. **跨层保留相同列**。原有每层压紧会先扫描输入，计算后又恢复完整宽度。[StripePlan.cs](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32/StripePlan.cs) 在首层后找出 24 行共有的重复后缀，每行单独比较全部 16 通道的位模式，允许不同行的值不同。至少 17 列重复时，连续 20 组卷积和激活在原图工作区交替写入，仍按每层原先的精度与顺序运算。深度卷积前补足左右邻域，移除列数是水平步幅的倍数。在涉及全局平均的层之前恢复所有列的出现次数。逐节点跟踪、截断执行或重复不足时走已有路径。没有跨图片缓存。
3. **边界处理**。对相同列的搜索每次前移四列，进一步细化到每列的调优中位从 97.96 降到 97.67 行/s，保留四列一组。5×5 深度卷积支持偶数紧凑宽度，末块与前一个重叠写入同一结果。四核跨层方案单独对照 401.97 → 413.05 行/s，CPU 9.70 → 9.48 ms/行。新增计划描述符预算 4 KiB，四会话受控内存 49,496,636 → 49,500,732 B，释放后归零。
4. **全部类别概率**。专包新增 [CreateProbabilitySession](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32/README.md)。.NET 9–11 的 FP32 FMA 路径直接在调用方输出中写 logits，在已结束使用的图工作区暂存 52,992 B 双精度指数值，省去前 6,624 列的第二次指数运算。最后一列分母先转 double 再减，分子先做 float 减法，保留既有舍入。普通文字会话仍走 Top1。严格策略和无 AVX2/FMA 走完整图，.NET 8 的 FP32 FMA 复用原 Softmax。

### 各行宽的平均耗时

按等比缩放到高 48 后的宽度分组，先取一轮内的均值，再取三轮中位数。单位为毫秒。

|宽度|≤96|97–192|193–320|321–640|>640|
|---|---:|---:|---:|---:|---:|
|样本数|127|338|239|222|74|
|第三轮|7.28|8.90|10.85|11.17|11.17|
|第四轮|6.64|8.42|10.68|11.14|11.16|

短行节省约 8.8%。超过 320 的行在基准中仍整体缩放到 320 × 48，右侧几乎没有共同的空白段。长行和密集文档的下一处瓶颈仍是大通道投影。没有证据表明所有设备都能达到相同增幅。

## 精度与内存

- 逐项复算第三轮的 1,000 份完整概率 SHA-256，2.65 亿个 FP32 值对应的文件全部吻合。新旧裁剪的文字、ID、逐字分数和置信度相同，整页每轮 2,953 个框的坐标、顺序、分数、文字和置信度不变。跨框架坐标与文字也一致，检测分数最大绝对差低于 0.01124，置信度低于 0.00032。CER 33.99%，整行准确率 55.9%，精度没有提高。标注子集与两版一致性核对的分母见 [quality.json](quality.json)。
- [OcrImage.LoadInto](../../../src/Maomi.LLM.Runtime.Ocr.Helper/README.md) 接收调用者独占的 RGB24 存储。图像及其裁剪借用本次写入的前缀，所有读者结束后才可复用。Runner 每个 worker 启动时预留 16 MiB，四核最多 64 MiB。进程启动后运行 100 页，和第四轮默认解码单独对照，吞吐 13.39 → 13.34 页/s，CPU 282.97 → 284.84 ms/页，首次 684.62 → 813.31 ms，工作集峰值 727.27 → 391.98 MiB。每页托管分配 5.22 → 0.93 MB，下降 82.1%，不含计时前的缓冲预留。复用优先解决大数组分配。

## 8 路并发上传整页

[每轮 HTTP](http.csv) · [请求时序](requests.csv) · [三套 Maomi 配置逐条比对](paired.csv) · [等长持续压测](long.csv) · [工作集](memory.csv)

同一 Kestrel 实验服务的 `/v1/ocr/document`，4 个活动页、4 个共享 CPU 许可，每次调度一行。客户端计时含本机上传、排队、解码、检测、裁剪、识别和接收完整 JSON。服务端每轮重新启动，3 张预热图不计入吞吐。参考框架替换两个网络，解码、字典和行调度一致。正式框架对照均使用默认解码。复用组同样执行所有图像处理，单独列为内存实验。

|版本|页/s|客户端 P95 ms|排队 P95 ms|CPU ms/页|峰值工作集 MiB|
|---|---:|---:|---:|---:|---:|
|第三轮|13.22|1,183.22|556.39|297.50|725.27|
|第四轮|13.82|1,117.85|505.29|285.78|727.67|
|第四轮复用 RGB|13.79|1,116.22|504.06|286.25|493.45|
|OpenVINO|10.30|1,551.67|724.01|383.75|642.57|
|ONNX Runtime|7.34|2,184.22|999.37|538.28|604.77|

15 轮 1,500 张请求全部成功，每轮 2,953 个框坐标、顺序和文字一致。默认解码比同轮第三版快 4.5%，领先 OV 34.2%、ORT 88.3%。复用组吞吐差异小于 0.3%，每页托管分配从 6.19 降至 2.31 MB，包含预热后首次扩容。独立服务的开关是 `OCR_REUSE_RGB=1`。返回页面之前等待所有行工作线程离开，随后归还图片存储。

### 同一进程连续处理 2,400 页

三组各在独立进程内重复同一组 100 页 24 次。每组 2,400 次请求全部成功，70,872 个框的坐标、分数、顺序、文字和置信度逐项相同。每组只做了一次连续实验，结果与短测分开。工作集由客户端约每 0.1 秒采样，峰值指采样最大值。

|配置|墙钟秒|页/s|客户端 P95 ms|分配 MB/页|Gen 2 回收|峰值 MiB|结束 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|默认解码|173.04|13.87|1,132.44|5.58|35|1,271.37|712.98|
|复用 RGB|172.50|13.91|1,132.25|1.30|6|1,112.66|1,081.89|
|复用 RGB + 512 MiB 托管堆预算|173.10|13.86|1,143.24|1.31|30|528.79|479.57|

复用使每页托管分配减少 76.7%，峰值下降 12.5%。即使归还了所有图像，结束时工作集仍比默认解码高 368.91 MiB。工作集还包含原生分配、运行时保留段、模型和图工作区。活跃页、排队页、在途像素、在用缓冲、计算许可均已归零。进程停止时会话和受控预算也归零。三分钟不足以确定长时间内存上限。

[附加实验](budget.csv)只对独立的 Kestrel 实验进程设置 `DOTNET_GCHeapHardLimit=20000000`（十六进制字节数），与复用组使用同一份输入、调度和核数。宿主增加可用托管内存统计，实测为 536,870,912 B。[100 页冒烟](budget-smoke.csv)后另起进程完整测试 2,400 页。与不限堆的复用组相比，工作集峰值降低 52.5%，结束时少 602.32 MiB。代价是 Gen 2 回收从 6 次增加到 30 次，吞吐降低 0.35%，P95 增加 10.99 ms。托管堆预算无法限制整个进程的工作集。该设置对进程内其他模型也有影响，未写入生产默认配置。

## 实际 Web 检测接口

[短测](detect.csv) · [连续请求](detect-long.csv) · [单会话](detect-one.csv)。实际启动 `Maomi.LLM.Web`，加载 `pp-ocrv6-tiny-det-onnx`，使用 `POST /v1/ocr/detect` 上传图片。这个接口只返回检测框及分数，和上面的整页文字服务工作量不同。生产参数 `MAOMI_OCR_TINY_REUSE_RGB=1` 将每块缓冲绑定到一个独占 Tiny 会话，处理结束只返回独立的框数据。默认 0 维持原有分配方式。停用模型时清空会话引用。其他模型不共享缓冲。

- 四个性能核、最多四会话、8 客户端，100 页三轮交替。吞吐 101.71 → 104.12 张/s，P95 117.09 → 112.70 ms，峰值 515.97 → 445.29 MiB，CPU 37.50 → 37.66 ms/张。第二次复用组 P95 达 131.99 ms，高于同轮默认的 117.09 ms。
- 各连续 1,200 次请求，吞吐 107.46 → 108.29 张/s，P95 111.78 → 107.18 ms，峰值 649.86 → 631.94 MiB，结束工作集 596.90 → 631.94 MiB。35,436 个框和分数相同。
- 额外把可见处理器和会话数都限制为一，进程亲和性仍是四核。100 页一轮，吞吐 28.64 → 28.74 张/s，P95 487.93 → 497.39 ms，峰值 302.14 → 279.76 MiB。每组都成功停用并回到本地可加载状态。吞吐改善有限，建议按负载评估是否开启。

## 正确性检查

- [全宽度回归](../fourth_widths.py)逐一生成 0 到 320 的有效宽度，再加 24 组各行长度不同、末列不同或带符号零的输入。345 份输出合计 91,425,000 个概率与第三轮逐字节相同。该检查不用于报告速度。另用未对齐输入核对 8 种偶数宽度的深度卷积，验证重复行、末通道位差、反向展开、低精度舍入敏感的末类别以及用户缓冲区重叠。
- [解码与恢复](recovery.json)覆盖 100 页全部像素、裁剪和缓冲越界哨兵。另设 1 个活动页、1 个排队名额、12 ms 队列超时来触发过载。100 个请求中 2 个成功，94 个被拒，4 个超时。模拟客户端断开后，活动页、在用缓冲、像素和许可归零，下一请求成功且输出与预热基线相同。故障注入不计入吞吐。
- 外部 .NET 参考宿主与 HTTP 参考宿主均用已有相同依赖缓存离线重建通过。正式复测使用上轮冻结的参考二进制。
- `artifacts/ocr-cpu/validation/fourth` 中的工程验收覆盖 .NET 8、9、10、11 下 120 份 Debug 和 Release 构建、15 个本地包、55 项消费端检查和 110 次加载。常规验证共 96 条命令通过，10 组测试包含 Runtime 288/288、真实模型、图计划、资源释放、Web 队列、解码与公开 API。另对 v4 识别和 v6 Tiny 检测两个专用包执行 8 次跨版本独立消费、4 次禁用 AVX2 或硬件内在函数的回退、2 次 Windows x64 NativeAOT 验证。

## 仍需优化的部分

四核完整概率相对 OpenVINO 领先 16.1%，离领先 20% 还差约 13.3 行/s。单核 P95 和整页首次耗时也没有改善。下一步按有效宽度分开跟踪 240、480 通道的投影，测量每层的计算、缓存未命中和写回成本，用宽行与密集页面的 CPU 毫秒验证收益。超宽行存在整行缩放引起的信息损失，切片或改分辨率会改变模型输入，应单独验证 CER、顺序和框级精度。以上结果尚未在 AMD、Linux 或 ARM 上复测。

## 如何复测

从第四轮代码根目录开始，使用空白实验目录。模型下载与转换、输入与清单、预热集、参考框架、外部原始识别图和静态字典的说明见[首轮](../README.md)、[参考环境](../reference/README.md)和[第三轮](../recognition/README.md)。准备 `artifacts/ocr-cpu` 下的 `models`、`data`、`rec`、`det`、`base`、`reference` 和验证清单，检查 `run.py` 的 D 目录。参考环境需要相同版本的 `Host.dll` 与 `OcrHttpReference.dll`。CPU 编号按机器调整，正式测试使用同一组物理核，每次只运行一个基准。结果存在时脚本可能续跑，重新计时应换用新目录。

第三轮归档的 `maomi_llm/` 是基于 ad246ee 的覆盖文件。先构建基线，再使用本轮源码。下列示例适用于本次 Windows 工作树布局。

```powershell
$b = "benchmarks/OcrCpu"
$a = "artifacts/ocr-cpu"
git worktree add --detach ../ocr-third ad246ee
Expand-Archive "$a/ocr-recognition-source.zip" "$a/third-src"
Copy-Item "$a/third-src/maomi_llm/*" ../ocr-third -Recurse -Force
Push-Location ../ocr-third
python "$b/build.py" recfinal
python "$b/build.py" v4final-net --kind v4net
dotnet build "$b/http" -c Release -p:NuGetAudit=false -o "$a/http/recfinal"
Pop-Location
Copy-Item "../ocr-third/$a/recfinal" "$a/recfinal" -Recurse
Copy-Item "../ocr-third/$a/v4final-net" "$a/v4final-net" -Recurse
New-Item -ItemType Directory -Force "$a/http" | Out-Null
Copy-Item "../ocr-third/$a/http/recfinal" "$a/http/recfinal" -Recurse
python "$b/build.py" fourth
python "$b/build.py" fourth-net --kind v4net
Copy-Item "$a/fourth" "$a/borrowed" -Recurse
dotnet build "$b/http" -c Release -p:NuGetAudit=false -o "$a/http/fourth"
dotnet build src/Maomi.LLM.Web -c Release -p:NuGetAudit=false -o "$a/http/web4"
python "$b/reference/build_host.py"
python "$b/http_compare.py" refonly
python "$b/fourth.py" proof rec-net crop single page
python "$b/fourth_http.py" short long
python "$b/fourth_detect.py"
python "$b/fourth_widths.py"
dotnet build "$b/http" -c Release -p:NuGetAudit=false -o "$a/http/budget4"
python "$b/fourth_budget.py"
```

`fourth` 与 `borrowed` 目录使用完全相同的二进制，脚本只对复用组传入环境变量。概率文件导出与合成边界测试需额外约 1.9 GB，导出时的吞吐不进入计时表。调优阶段的 `point-try`、`point-check`、`stripe-try`、`stripe-check` 按原始运行摘要保留。复建淘汰的点卷积候选时把 [point_trials.py](../point_trials.py) 复制到第三轮工作树的 `benchmarks/OcrCpu`，在该树运行 `python benchmarks/OcrCpu/point_trials.py build tune`。这些候选没有进入模型发布包。

```powershell
python "$b/validation/assets.py"
python "$b/validation/validate.py" all --name fourth
python "$b/validation/specialized.py" --name fourth
python "$b/validation/specialized.py" --name fourth --aot
python "$b/validation/report.py" --name fourth
python "$b/fourth_report.py"
python "$b/fourth_charts.py"
python "$b/check_docs.py"
```

图表默认写入相邻的 `../maomi-docs/docs/zh/maomi_runtime`。核对脚本会读取该目录中的 `04-ocr.md`、SVG 与数据表。单独复算可以指定 `fourth_report.py inference`、`web` 或 `trials`。本机使用 [fourth_bundle.py](../fourth_bundle.py) 归档，要求源码和独立文档仓分别位于 ad246ee、d0fb092，第三轮压缩包完整保留。源码包 `artifacts/ocr-cpu/ocr-fourth-source.zip` 带累计增量和相对第三轮的文件摘要差异，证据包 `ocr-fourth-evidence.zip` 收录数值与脚本。两者都包含 SHA-256 清单。排除原始图片、模型、标签、识别文字、外部二进制和完整概率文件。
