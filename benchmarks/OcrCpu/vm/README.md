# OCR 主分支 Linux 虚拟机复测

2026 年 12 月 23 日从合并提交 `b5103a5` 构建，.NET 11.0.0 Release self-contained linux-x64。宿主机是 Intel Core i5-13600KF。QEMU 使用 WHPX、Haswell-noTSX、4 vCPU、8 GiB，客户机 Alpine Linux 3.23.8，内核 6.18.67-0-virt，用户空间为 Ubuntu Base 24.04.4 chroot。AVX2 和 FMA 可用，关闭 swap，未用 GPU。各任务依次运行。Pleias 是唯一额外引用的开发版模型适配器，未包含在该合并提交中。

| 测试 | RCTW-17 | Total-Text |
| --- | ---: | ---: |
| 四会话 Tiny FP32，Maomi.LLM 张/秒 | 136.63 | 141.70 |
| 四会话 OpenVINO 张/秒 | 119.11 | 120.30 |
| 四工作线程 PyTorch 张/秒 | 80.13 | 83.60 |
| 产品 Web 检测，张/秒 | 76.17 | 103.27 |
| 整页基准宿主，页/秒 | 41.98 | 38.60 |
| 整页客户端 P95 ms | 261.85 | 292.84 |

## 输入与计时

- [场景图准备与评分](../sixth/README.md)中的两份固化测试清单，共 120 和 300 张。每轮按同一顺序送入各检测引擎。Python 随机种子为 `20261223 + r`，HTTP 为 `20261222 + r`，`r` 从零开始。测试分开预热，排除模型加载。场景图关闭 .NET 分层编译和 ReadyToRun。
- [纯检测](results/ocr-vm-network.csv)使用 [Runner](../Runner/Runner.csproj) 的 `det-net` 路径及[参考宿主](../reference/run.py)。静态 1×3×640×640 FP32 张量至概率图，batch 1。单核限制到虚拟 CPU 1，三轮。四核使用 1、2、4 个会话，五轮。OpenVINO 2026.5.1 使用静态 FP32，对应 1、2、4 个流，Maomi 和 OpenVINO 每轮交替先后顺序。PyTorch 2.6.0 CPU 在单独的五轮中使用[冻结导出](../sixth/export_jit.py)，以 `torch.jit.load` 加载，4 个工作线程共享模块，每个工作线程使用 1 个计算线程。吞吐按图数除以墙钟秒数计算。P50 为中位数，P95、P99 为最近秩，时间单位 ms。各列分别取跨轮中位数，保留波动较大的轮次。
- [HTTP](results/ocr-vm-http.csv)使用[驱动](../http/run.py)的 Linux 自包含发布程序，8 个客户端和服务共享 4 vCPU，二进制上传，4 个活动页，复用 RGB，3 次预热。`web` 为产品检测，`page` 为整页基准宿主，使用 Tiny FP32 检测和 v4 FP32 GGUF 识别。`cycles=1` 各跑三轮，`cycles=20` 是单进程连续 2,400 页。共 4,920 次成功请求，全部与串行参考输出逐字段核对。[RSS 采样](results/ocr-vm-memory.csv)只测服务进程。
- [概率图](results/ocr-vm-proof.csv)另跑一次四会话，按图片 ID 与 Windows 同版四会话 SHA-256 对照。[Total-Text 评分](results/ocr-vm-quality.csv)取 VM 返回结果，用 [detect](../sixth/report.py) 评分，三轮一致。水平外接框按 IoU ≥ 0.5 贪心匹配，对未匹配预测框，如果任何一个忽略区域覆盖了预测框至少一半面积，则剔除该框。未提供可用标注的 3 张 Total-Text 图片及 RCTW-17 测试子集只计时。
- [单行](results/ocr-vm-lines.csv)使用 176 行 RGB24、1,035 个含空白及大小写的参考字符，预热最后 10 行。17 个模型顺序调用，默认分层编译。单核对照关闭分层编译，Tiny ONNX、SimdPaddleOCR 和等权重 TorchScript 各测三轮，按总耗时选居中轮。llama.cpp b13304 使用 OvisOCR3 Q4_K_M、Q8_0 视觉投影，单线程单轮，包含回环 HTTP 与生成，每行最多 96 token。
- [四张样图](results/ocr-vm-pages.csv)按 agenda、order、page-0、page-1 顺序，先解码，每图预热一次再测五次。检测器用 ONNX，识别器用 Safetensors。按 IoU ≥ 0.5 一一匹配，去掉空白后判断文字。每组 `loadMs`、`warmupMs` 和框统计在各次记录中重复，汇总只取一次。Indra 与 Pleias 分开测量，Pleias 使用 pleias-ocr 2.1.1、ONNX Runtime 1.23.2 及 4 线程。

## 权重校验

| 输入 | SHA-256 |
| --- | --- |
| Tiny 检测 ONNX | `193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8` |
| 检测 TorchScript | `4907021a2a36c958a0c1b820f082dba7e336c5aed2b37c400dd722ac45ca34d6` |
| 整页 v4 FP32 GGUF | `746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7` |
| 单行 Tiny ONNX | `9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6` |
| 单行 Tiny TorchScript | `af7fb796125d8b867f07eb54c93558d49cda87fb0c0d6435a2e1a8cfda908e25` |

## 核对文档

在代码仓库根目录执行以下命令，参数为内容仓库的中文 Runtime 目录。校验程序同时检查英文目录、CSV 与图表、样本数、跨轮中位数和文档引用。公开文件只保留统计信息，不含测试集图像、识别文本或服务器日志。

```powershell
python benchmarks/OcrCpu/check_docs.py ../maomi-docs/docs/zh/maomi_runtime
```
