# 第三轮 · PP-OCRv4 中文识别 FP32 专用内核

2026-12-22，Windows 11 26300、i5-13600KF、.NET 11.0.100、AVX2/FMA，固定逻辑 CPU 2、4、6、8，单核用 CPU 2。**四核从裁剪到文字 397.42 行/s，文件到整页文字 12.76 页/s**。相同四核下，同轮 OpenVINO 分别为 330.14 和 9.63，领先 20.4% 和 32.4%。单独返回全部概率时领先 12.1%。不同工作量分别比较。

[统计与分位数](rounds.csv) · [按样本分段耗时](samples.csv) · [行宽分组](width.csv) · [旧版与新版 HTTP](http.csv) · [跨框架 HTTP](cross-http.csv) · [精度](quality.json) · [完整概率文件哈希](probabilities.csv) · [逐步实验](trials.csv) · [插桩节点计时](stages.csv)

## 使用哪个包

独立模型包 [Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32/README.md) 的 `PpOcrV4Fp32Runtime.Load` 和显式启用 FP32 累加的 `Adapter` 采用本轮实现。模型仍是 PP-OCRv4 中文识别固定图，输入高 48、宽 320，字典 6,625 类。原 v4 包以及其他代际保持原执行路径。只有专用包注册了本轮卷积、池化和分类器。公共 PaddleCtc 验证内存区间、控制图回退并复用 Softmax 行归约。通用 Runtime 未修改。没有增加新的权重文件或原生推理依赖。

```csharp
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

using var reader = PpOcrV4Fp32Runtime.Load("rec-f32.gguf");
var pixels = File.ReadAllBytes("line-0.gray8");
var image = new ImageView(pixels, 236, 64, 239, ImagePixelFormat.Gray8);
var result = reader.Run(in image);
Console.WriteLine(result.Text);
```

## 测量边界与分母

[第二轮](../specialized/README.md)归档的专用包版本为 `verified`，当前是 `recfinal`。两者使用同一 Tiny 640×640 FP32 检测器、相同 v4 GGUF 和加载精度。单核和四核均复跑旧版。为便于审核，纯网络另以原始 v4 显式 FP32 完整图为基线 `legacy-net`，用 `v4final-net` 从专包同一内部分类器导出完整 Softmax，常规 API 只计算可见文字需要的概率。没有把 Top1 与完整概率混比。

使用[首轮冻结数据及顺序](../data/README.md)，三轮种子 20261222–20261224，调优 95 行、10 页和预热图片单独准备。每轮各引擎串行交替执行，表中各列独立取中位数，1,000 行和 100 页均为完整工作量。4 个工作线程各用 1 核，batch=1。关闭分层编译及 ReadyToRun。整页用同一 .NET 图片解码、预处理、DB 框提取、行裁剪、宽行适配、CTC 字典与阅读顺序。100 页含中英文、表格、票据、扫描件、合成宽行与界面。文件读取可能命中系统缓存。横向矩形框，不含方向分类和透视去斜。未测试其他 CPU 或操作系统。

|工作量|上一版|专用包|OpenVINO 2026.5.1|ONNX Runtime 1.32.0|
|---|---:|---:|---:|---:|
|单核裁剪到文字，行/s|90.79|99.70|未测|未测|
|四核张量到完整概率，行/s|335.16|384.88|343.19|237.95|
|四核裁剪到文字，行/s|362.04|397.42|330.14|231.19|
|裁剪 CPU ms/行|10.84|9.75|11.89|16.83|
|裁剪 P95 ms|12.71|11.66|12.47|18.02|
|四核文件到文字，页/s|11.21|12.76|9.63|6.84|
|整页 CPU ms/页|329.38|296.09|385.16|541.56|
|整页 P95 ms|978.52|873.84|1,152.73|1,633.34|
|整页峰值工作集 MiB|742.54|715.73|613.93|531.82|

裁剪新三轮 397.42、400.92、394.43 行/s，比上一版高 9.8%。相对 OV 仅在中位数越过 20%，未保证每轮都在 20% 以上。整页新三轮 12.76、12.39、12.99 页/s，旧三轮 11.18、11.21、11.72，比上一版高 13.8%。纯网络 379.27、385.64、384.88。首轮 Paddle Inference 2.6.2 的 1×4、批量 8 为 163.15 行/s，见[历史参考](../reference/README.md)，本轮只复测表现较强的 OV 和 ORT。没有用其他 PyTorch 模型做替代对照。

四核按页平均分段再取各轮中位数，识别 295.03 → 263.74 ms，检测 29.04 → 28.67 ms，解码 6.26 → 6.19 ms，读取 0.25 → 0.24 ms，裁剪 0.19 → 0.18 ms。页面并发会让单页各阶段总耗时大于墙钟时间除以页面数。裁剪进程模型加载 163.43 → 170.07 ms，首次识别 90.84 → 96.19 ms，峰值 122.84 → 117.39 MiB。新版整页进程仍比两个参考实现占用更多内存。

## 从热点到专用实现

下表来自同一单核 10 页、328 行。每行给出该组节点的**累计毫秒**，融合结果记在首个节点。插桩用来定位和复核热点，正式吞吐使用单独的非插桩 Release 构建。

|改动|前|后|实现与约束|
|---|---:|---:|---|
|节点 9–16|56.26|14.93|原卷积输出与激活末端部分重叠。改为直接写入不与卷积输入重叠的最终槽，先原地激活再逆序展开|
|节点 57–64|152.61|58.01|同上。检查生命周期、唯一消费者、完整七步激活和可用前缀，按位比较完整相邻特征|
|节点 237|43.62|3.01|[FinalPool.cs](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32/FinalPool.cs) 对 3×2 窗按原顺序以 double 求和除 6，转置分块后按通道连续写入|
|8 个 5×5 深度卷积|271.70|179.83|[DepthFive.cs](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32/DepthFive.cs) 在 240/480 通道、宽 80 上每次计算 8 个相邻位置，边缘跳过无效项，保留 tap 次序|
|CTC 投影与选择|235.45|187.10|[Classifier.cs](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32/Classifier.cs) 让全部 40 个时间步共享同一片 24 列权重，4×24 共 12 个向量累加器，前 6,624 列按序 FP32 FMA 后加偏置，末列保持 double|
|节点 238、353|81.99|52.37|[Sequence.cs](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32/Sequence.cs) 对 40 个位置展开左中右三项，用掩码还原边缘累加器，不读取边界外的数据|

两组直写的卷积输出起点和激活输出起点分别为 245760/491520、491520/983040 字节，原始输出长度 491520、983040 字节。仅看起点不同会漏掉重叠。专用计划使输入与最终写入分离，跟踪、截断或不满足布局条件时走已有路径。预排深度卷积和分类器替换原面板，新增描述符预算 8,192 B，四会话受控内存从 49,488,444 增至 49,496,636 B，关闭后为零。全部 logits 在原图工作区的峰值范围内复用。

独立的 .NET 11 JIT 反汇编见证据包 `raw/rec-classifier.asm`。分类器主循环每次迭代加载 3 个权重向量，广播 4 个标量，执行 12 条向量 FMA，循环体内没有 YMM 寄存器写回栈。函数进出时仍按 Windows ABI 保存和恢复非易失寄存器。

**舍弃的尝试**。在私有构建中把 240/480 输出通道的 1×1 也改成 4×24。1,000 行四核三轮中位只从 397.79 增至 399.31 行/s，CPU 从 9.80 升到 9.89 ms/行，收益不稳定且实验构建重复保留面板。产品保留原 6×16。相同分块在 CTC 上有效，在空间点卷积上收益有限。序列卷积单核 95 行调优中位略降，1,000 行三轮四核配对从 391.89 到 394.74，结合节点计时保留。调优、补充消融和正式运行目录分别存放。

## 精度和剩余限制

- 1,000 行 × 40 个位置 × 6,625 类，完整 265,000,000 个 FP32 概率按文件逐字节相同。导出写盘的运行不进入性能表。三轮新旧返回文字、类别 ID、逐字分数和平均置信度相同。100 页每轮 2,953 个框，坐标、顺序、分数、文字与置信度相同。
- 按 10,376 个字符计，CER 为 33.99%，整行准确率 55.9%。金额 97/116，日期 21/22，长编号 85/104，绝对精度未提升。超宽行仍整体适配固定画布，裁剪中 296 行等比宽度超过 320，整页中有 369 个超宽框。不能把提速解释为改善了宽行识别。
- 等比宽度 ≤96、97–192、193–320、321–640、>640 的新版每行平均耗时分别为 7.29、8.95、10.95、11.32、11.26 ms。每档先按轮取平均，再取三轮中位数。短行有更多相邻完全相同的特征。长行和密集页面仍受 240/480 通道投影限制。9 个大点卷积在最终插桩中累计约 1,958 ms。未证明该设备已达到全链路上限。

## 从上传到整页文字

在本机回环地址运行独立 Kestrel 实验服务，8 路客户端、4 页同时处理、检测单线程、每次调度一行，检测与识别共用 4 核。客户端计时包含上传、排队、解码、检测、识别、序列化和读完响应。服务端 CPU 和工作集单独计量。生产端 `POST /v1/ocr/detect` 仅返回检测框，第二轮的 101.53 张/s 不属于本表。

|实验组|引擎|页/s|客户端 P95 ms|排队 P95 ms|CPU ms/页|峰值工作集 MiB|
|---|---|---:|---:|---:|---:|---:|
|版本配对|上一版|11.99|1,323.15|613.92|330.16|735.23|
|版本配对|新版|13.31|1,127.45|525.57|299.06|726.39|
|框架对照|新版|13.34|1,174.82|545.29|297.19|722.29|
|框架对照|OpenVINO|10.26|1,558.57|719.15|385.16|623.77|
|框架对照|ONNX Runtime|7.11|2,198.19|1,013.18|557.66|614.17|

- 版本配对 6 轮，每版 300 页。8,859 个文字框的位置、分数、顺序、文字和置信度完全相同。吞吐提升 11.0%，客户端 P95 降低 14.8%，CPU 从平均 3.95 核变为 3.96 核。
- 跨框架 9 轮，均为 100/100 成功。新版比 OV 和 ORT 分别多处理 30.0% 和 87.7% 的页面。三者每轮 2,953 个框的位置、顺序和文字相同，检测分数的最大绝对差小于 0.01124，文字置信度差小于 0.00032。每轮服务进程独立启动，加载与预热不计入吞吐。两组实验各自比较，避免跨组相除。

### 同一进程连续上传

[连续请求数据](soak.csv)和[每 30 秒的采样](memory.csv)来自另一轮 8 路并发。将相同的 100 页顺序重复 24 次，179.67 秒内 2,400 次请求全部成功，13.36 页/s，客户端 P95 为 1,184.84 ms，逐条核对 70,872 个框及对应文字、分数和置信度。结束时队列、活动页、在途像素和计算许可占用均为零。工作集峰值 1,003.21 MiB，结束时 788.57 MiB。六个时间窗工作集中位数依次为 707、852、948、855、816 和 762 MiB。持续负载的工作集明显超过短测，约三分钟的观察不足以推断长时间运行的上界。

## 工程验收

- `artifacts/ocr-cpu/validation/recfinal` 中 .NET 8–11、Debug / Release 共 120 份构建，15 个本地 NuGet 包。95 条验收命令均成功，含 9 组测试命令，Runtime 288/288。常规消费端 55 项检查、110 次加载，覆盖关 AVX2、关 FMA、纯标量与 win-x64 NativeAOT。常规 v4 默认加载与显式 FP32 最大绝对差为 3.6 × 10⁻⁷，这和同精度新旧内核的逐位对比是两项检查。
- 两个独立包另做 8 项跨版本、4 项无 AVX2 或标量、2 项 win-x64 NativeAOT 消费测试。[KernelChecks.cs](../../../tests/Maomi.LLM.Ocr.PpOcrV4.Fp32.Consumer/KernelChecks.cs) 对非对齐输入逐值检查深度卷积、两处序列卷积、池化与全部 265,000 个分类 logits。12 行真实输入与旧 API 核对。外部 HTTP 参考宿主在独立目录复用相同依赖缓存重建成功。

## 复现与归档

使用空白实验目录，识别图、字典、权重、冻结图片、预热集、参考运行环境和串行检测结果按[首轮](../README.md)与[外部参考](../reference/README.md)准备。需要 `artifacts/ocr-cpu/{data,det,models,rec,reference}`，包括 `det/rows.jsonl` 和 `rec/manifest.jsonl`。检查 [run.py](../run.py) 的外部模型目录 D 和本机核心编号。保留首轮 `base` 的 Runtime 和图片库供参考宿主使用。下述命令从第三轮代码根目录运行，旧包使用本机保留的第二轮源码归档。首次复建需为独立工作树和解压目录选择空路径。

```powershell
$b = "benchmarks/OcrCpu"
$a = "artifacts/ocr-cpu"
git worktree add --detach ../ocr-second ad246ee
Expand-Archive "$a/ocr-specialized-source.zip" "$a/second-src"
Copy-Item "$a/second-src/maomi_llm/*" ../ocr-second -Recurse -Force
dotnet build "../ocr-second/$b/Runner" -c Release -p:NuGetAudit=false -o "$a/verified"
dotnet build "../ocr-second/$b/http" -c Release -p:NuGetAudit=false -o "$a/http/dedicated"
python "$b/build.py" recfinal
dotnet build "$b/http" -c Release -p:NuGetAudit=false -o "$a/http/recfinal"
python "$b/build.py" legacy-net --kind net
python "$b/build.py" v4final-net --kind v4net
python "$b/reference/build_host.py"
python "$b/http_compare.py" refonly
python "$b/recognition.py" paired web single
python "$b/recognition.py" probability network
python "$b/recognition.py" cross_web
```

完整概率导出两版共需约 2.12 GB。正式测速与插桩分开。脚本会复用部分已有结果，重测时更换实验目录。图表默认输出到相邻的 `../maomi-docs/docs/zh/maomi_runtime`，也可给后两个脚本传入文章目录。历史候选的节点计时和调优表独立保留，只有 5 份插桩文件都存在才重算。早期 [4×24 点卷积实验](../recognition_trials.py) 使用尚未加序列卷积的 ctc3 源码，当前重跑会叠加后续改动。

```powershell
$env:DOTNET_ReadyToRun = "0"
python "$b/http/run.py" --mode v4 --threads 1 --clients 8 --cycles 24 --det "$a/models/det.onnx" --v4 "$a/models/v4.gguf" --dll "$a/http/recfinal/OcrHttp.dll" --out "$a/http/rec-soak"
python "$b/http/verify.py" --out "$b/recognition/soak.csv" --serial "$a/rec-accept/page-verified-w4t1b1-r0/rows.jsonl" "$a/http/rec-soak"
Remove-Item Env:DOTNET_ReadyToRun
python "$b/recognition_report.py"
python "$b/recognition_charts.py"
python "$b/check_docs.py"
python "$b/validation/assets.py"
python "$b/validation/validate.py" all --name recfinal
python "$b/validation/report.py" --name recfinal
python "$b/validation/specialized.py" --name recfinal
python "$b/validation/specialized.py" --name recfinal --aot
```

[归档脚本](../recognition_bundle.py) 在 `artifacts/ocr-cpu` 生成 `ocr-recognition-source.zip`（相对 ad246ee 和文档 d0fb092 的累计变更）与 `ocr-recognition-evidence.zip`（数值、逐请求计时、验证和脚本）。每个压缩包带 SHA-256 文件清单。保留第二轮源码包以重建配对基线。归档排除模型、图片、原始标注、识别文本、概率二进制和第三方库。
