# 第七轮 · 低置信度单行 OCR 复核

本实验的原生识别路径复用 `PpOcrV4Fp32Runtime.Load` 和 `Runner/LineFit.cs`。当读者显式开启复核且 CTC 平均置信度小于 0.8 时，C# 客户端把同一个 PNG 裁剪发给本机的 PaddleOCR-VL 1.8 服务。每次只处理一个裁剪，保留基线、视觉模型原始候选、是否回退和最终输出。它是独立的测试程序，不改动生产包依赖，也不会默认发送图片。

## 运行

从隔离仓库根目录执行。依赖第六轮的公开样本、`artifacts/ocr-cpu/models/v4.gguf`、.NET 11、Python 3 与 psutil。启用复核还需第六轮的本地 llama.cpp、语言模型和视觉投影权重，见[第六轮的环境说明](../../sixth/README.md)。测试前检查权重 SHA-256。

```powershell
$b = 'benchmarks/OcrCpu/seventh/hybrid'
dotnet build $b -c Release -f net11.0 -o G:/ocr-seven/hybrid/bin -p:NuGetAudit=false
python -B "$b/test_measure.py"
python -B "$b/measure.py" --review
```

默认每套 64 个正式样本，两个独立预热样本。去掉 `--review` 仅运行 CTC。多轮测试可传 `--rounds 3`，每轮用相同的 64 个样本重新排顺序。输出默认在 `G:/ocr-seven/hybrid/results`。重复实验时使用 `--out G:/ocr-seven/hybrid/results-2` 指定新目录，避免覆盖已有证据。

已有本机服务也可直接使用编译后的程序运行一个清单。下面的例子要求服务别名是 `ocr`，并使用运行时的实际监听端口替换 8080。省略 `--review-port 8080` 时不会发出 HTTP 请求。

```powershell
dotnet G:/ocr-seven/hybrid/bin/Hybrid.dll artifacts/ocr-cpu/models/v4.gguf G:/ocr-seven/hybrid/results/rctw/input-0.jsonl G:/ocr-seven/hybrid/one --review-port 8080
```

## 数据与输出

- 从 `G:/ocr-six/{rctw,total}/lines.jsonl` 中排除旧 `http.jsonl` 涉及的页面和裁剪文件 SHA-256，按种子 `seven-vl-page-20261222/` 加样本 ID 的 SHA-256 排序，每个新页面只保留一个裁剪。选样不依赖识别结果。RCTW-17 仍来自第六轮带标注的 train 子集，Total-Text 来自有转录的 test 部分。此次与上轮阈值探索样本按页面隔离，但不能代表未知训练语料外的泛化水平。
- 模型进程读取的清单只含 ID、页面 ID、划分、路径和哈希。复核服务只接收 PNG 和提示词 `OCR:`。服务绑定 127.0.0.1，客户端禁用代理和重定向。关闭 GPU 和提示缓存，仅启用一个槽位。基线进程先单独运行，复核阶段跨数据集和轮次复用一个 llama-server。所有子进程共享固定逻辑核 2、4、6、8。
- 首个预热样本强制调用一次已开启的复核器。预热与测量分开。正式阶段从内存中的 PNG 开始计时，包括解码、缩放、CTC，以及触发时的编码、序列化、HTTP 往返、视觉推理和响应验证。磁盘读取、清单校验、模型加载和写结果在计时外。CPU 列中 `csharp_cpu_ms` 只覆盖正式阶段，`vl_cpu_ms` 还包括对应子进程预热，服务工作集峰值是进程启动以来的最高值。两列内存不能解释为同时达到的合计峰值。
- `summary.csv` 汇总各轮吞吐、P50/P95/P99、原始 CER、完全匹配率、纠正和改错数、复核及回退次数。CER 为字符编辑次数总和除以标注字符总数，不归一化。百分比字段 `baseline_cer`、`cer`、`baseline_exact` 和 `exact` 均按百分数记录，插入错误较多时 CER 可超过 100%。样本数较小时 P99 接近最大值。
- `rows.jsonl`、`warm.jsonl` 在本机保留逐条输出。未走复核时 `review` 为空。超时、HTTP 异常、无效 JSON、候选截断、缓存命中、空白或多行等无效输出都会保留原始 CTC 结果。每个复核请求最多 180 秒，用户主动取消会终止实验。复核请求不重试。驱动检查每个原始 CTC 结果和基线相同，验证路由、回退和输出顺序。
- 只有原生 CTC 基线与同一条路径加复核之间可做端到端取舍。这里的混合吞吐包含视觉模型调用，不能换算成同权重框架的推理倍率。
