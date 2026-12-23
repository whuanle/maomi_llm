# PyTorch CPU 整页和文本行参考主机

从工作树根目录运行 `python -B benchmarks/OcrCpu/sixth/bridge/build.py`。构建使用 Windows x64、VS 2026 C++、.NET 11 和当前 Python 安装的 PyTorch CPU wheel（本机为 2.6.0+cpu）。可通过 `--work` 更换默认的 `G:/ocr-six/bridge`。

需要已有的 `artifacts/ocr-cpu/reference/host-src` 和 `host`。脚本将 C# 源文件复制到工作目录，只向 Networks.Load 增加 torch 分支，复用现有参考主机的程序集、解码、归一化、DB 后处理、行裁剪、CTC 和计时逻辑。输出目录 `bin` 包含 Host.dll、ocr_torch.dll、LibTorch CPU 依赖和构建记录 bridge.json。无需启动 Python 推理进程。

将冻结的 TorchScript 模型和 `ctc-characters.json` 放到 `G:/ocr-six/jit`。模型接受 NCHW FP32，输出一个 CPU FP32 张量。检测模型从 `[1,3,640,640]` 输出 `[1,1,640,640]`，识别模型从 `[1,3,48,320]` 输出 `[1,40,6625]`。同一模型的只读权重由所有工作线程共享，输入直接使用各自固定的 C# 缓冲区。输出复制回各自的缓冲区，复制时间包含在计时中。

在已设置 CPU 亲和性（逻辑核 2、4、6、8）的测试进程中执行下列命令。更换输出路径以分别保留每轮结果。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:ONEDNN_DEFAULT_FPMATH_MODE = 'STRICT'
$env:DNNL_DEFAULT_FPMATH_MODE = 'STRICT'
$hostDll = 'G:/ocr-six/bridge/bin/Host.dll'
$rec = 'G:/ocr-six/jit/rec.pt'
$det = 'G:/ocr-six/jit/det.pt'
dotnet $hostDll page artifacts/ocr-cpu/data/pages-r0.jsonl test G:/ocr-six/bridge/page-r0 $rec $det 4 1 torch
dotnet $hostDll crop artifacts/ocr-cpu/data/lines-r0.jsonl test G:/ocr-six/bridge/crop-r0 $rec $det 4 1 torch
dotnet $hostDll line artifacts/ocr-cpu/data/lines-r0.jsonl test G:/ocr-six/bridge/line-r0 $rec $det 4 1 torch
```

`page` 包含读取、解码、检测和逐框识别。`line` 从文本行文件开始，`crop` 使用已解码的文本行。参数 `4 1` 表示四个并发工作线程，每个请求一个算子线程。每次启动只设置一次 LibTorch 的全局线程预算，跨算子并行固定为 1。沿用参考主机的 summary.json 和 rows.jsonl 格式，分配量为 .NET 托管分配，进程工作集还包含 LibTorch 占用。
