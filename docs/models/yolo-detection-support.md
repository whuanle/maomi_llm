# YOLO Detection Support Design

## Document status

- Status: Tasks 1–10 complete for the scoped implementation; YOLOv8n has real-model, package and Windows AOT evidence, while YOLO11n trained-model acceptance remains unavailable on this machine
- First implemented component: `tools/model-export/export_yolo_onnx.py`
- Graph compatibility: deterministic operator fixtures and a synthetic untrained YOLO11n graph pass; a trained YOLOv8n static FP32 opset-17 graph has completed real-model acceptance
- Runtime binding: ONNX compilation, FP32 layout validation, independent session buffers, cancellation, Busy handling, model/session lifetime, package consumers and Web behavior pass; the default managed policy enables AVX2/FMA FP32 accumulation and graph-level parallelism
- Verified real model: local `yolov8n.pt` SHA-256 `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95`; exported ONNX SHA-256 `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d`; 242 graph nodes, output `[1,84,8400]`
- Repeated acceptance: `bus.png` is stable at 5 boxes for 5 runs and `zidane.png` is stable at 3 boxes for 5 runs; the separate Release benchmark performs 98 exact repeated-detect checks per image. C# and Python/ONNX Runtime input tensors are exact and output tensors differ by at most the tolerance recorded in the frozen manifest
- Implementation plan: [YOLO Detection Support Implementation Plan](../superpowers/plans/2026-12-19-yolo-detection-support.md)
- Export usage: [model-export README](../../tools/model-export/README.md)

## Goal

为本仓库增加 Ultralytics YOLO 目标检测模型支持，使本地 `.pt` checkpoint 可以通过开发工具导出为 ONNX，再由 C# Runtime 在无 Python、PyTorch 或训练依赖的环境中执行 CPU 推理。

首版只保证 detection；不承诺 segmentation、pose、obb、classification 或直接加载 `.pt`。

## Scope

### 支持范围

首版目标：

- 官方和用户自定义 Ultralytics YOLO detection checkpoint，前提是导出图属于文档列出的静态 FP32 subset
- YOLOv5 legacy `4 + classes + objectness` detection 输出和 YOLOv8 / YOLO11 `4 + classes` 输出；YOLOv8n 已做真实权重验收，其余组合目前只有 layout/graph 契约测试或尚未供权重
- 固定 640×640 square input
- FP32 ONNX
- RGB24 raw image input
- 已编码 PNG / JPEG 图片，通过现有 StbImageSharp 扩展解码后进入 Runtime
- 用户传入 confidence threshold 和 IoU threshold
- 支持取消、并发会话隔离、边界检查和生命周期释放

可在首版完成后再评估：

- 动态 batch / height / width
- FP16 ONNX
- YOLOv10 end-to-end 输出
- INT8 ONNX
- segmentation / pose / OBB
- 多模型批量推理

### 不支持范围

- 不支持直接运行 `.pt`、`.engine`、`.torchscript`、`.tflite` 或 `.rknn`
- 不提供模型下载；模型来源、授权和训练权重由调用方提供
- 当前纯 C#/AOT Runtime 不嵌入 Ultralytics Python、PyTorch 或 ONNX Runtime；ONNX Runtime CPU 仅作为性能对比基线，后续高速后端必须独立包装，不能改变现有纯 C# 契约
- 不把 `.pt` 文件复制进发布目录或 NuGet 包

## Architecture

```text
本地 .pt
  -> tools/model-export/export_yolo_onnx.py
  -> yolo.onnx
  -> labels.txt
  -> meta.json

yolo.onnx + labels.txt
  -> YoloRuntime.Load(directory)
  -> YoloModel
  -> 独立 YoloSession
  -> preprocessor
  -> existing ModelLoader / Onnx graph / CpuScheduler
  -> raw tensor decode
  -> confidence filtering
  -> class-aware NMS
  -> YoloBox[]
```

首版优先复用现有纯 C# `Maomi.LLM.Runtime.Onnx` 后端。只有真实导出的官方模型证明图算子缺失时，再在该编译器中补充最小算子支持，不引入 Python、PyTorch 或通用第三方推理服务。

## Packages and files

### Recommended package layout

- `src/Maomi.LLM.Runtime.Vision.Yolo/`
  - YOLO 公共类型、加载器、会话和后处理
  - PackageId：`Maomi.LLM.Runtime.Vision.Yolo`
- `src/Maomi.LLM.Runtime.Vision.StbImageSharp/`
  - 编码图片与文件解码到 RGB24
  - PackageId：`Maomi.LLM.Runtime.Vision.StbImageSharp`
- `src/Maomi.LLM.Runtime.Onnx/`
  - 补充真实 YOLO 导出图所需的最小算子和融合路径
- `tests/Maomi.LLM.Yolo.Tests/`
  - 预处理、解码、NMS、生命周期、官方 ONNX 图和 AOT 验证
- `tools/model-export/export_yolo_onnx.py`
  - 已实现的本地 `.pt` 转 ONNX 工具

不增加独立的 Python 服务，也不把 Ultralytics 的 exporter 移进 C# 主机的运行时发布目录。

## Export package

转换工具生成以下目录：

```text
<model>-onnx/
├── <model>.onnx
├── labels.txt
└── meta.json
```

`labels.txt` 中每行一个类别名，行号对应类别 ID。

`meta.json` 固定 schema：

```json
{
  "schema": "maomi-yolo-onnx-export-v1",
  "task": "detect",
  "names": ["person", "car"],
  "source": {
    "name": "yolo11n.pt",
    "bytes": 123456,
    "sha256": "<source-sha256>"
  },
  "onnx": {
    "name": "yolo11n.onnx",
    "bytes": 123456,
    "sha256": "<onnx-sha256>",
    "inputs": [],
    "outputs": [],
    "opsets": []
  },
  "export": {
    "format": "onnx",
    "imgsz": [640, 640],
    "opset": 17,
    "dynamic": false,
    "simplify": true,
    "half": false,
    "end2end": false,
    "device": "cpu",
    "nms": false,
    "precision": "fp32"
  },
  "versions": {
    "ultralytics": "<version>",
    "torch": "<version>",
    "onnx": "<version>"
  }
}
```

导出工具必须完成：

- 检查输入后缀和实际文件存在性
- 不接受模型名、URL 或下载请求
- 复制到临时目录后再执行 Ultralytics export
- 验证 ONNX 图结构和单一 ONNX 输出文件
- 验证单一默认域 opset 为 11–17，且 metadata 导出参数、实际图和 C# Compiler 的 opset 一致
- 只有 `task == detect` 时允许导出
- 验证类别索引从 0 连续、名称非空且唯一，并验证 1 MiB labels / metadata 上限
- 验证静态 FP32 rank-3 输出与类别数构成无歧义的 supported detection layout
- 固定 `nms=False`、`end2end=False`，让 C# Runtime 自己执行后处理
- 只接受静态 640×640 FP32；`dynamic=True`、`half=True`、`end2end=True` 和 embedded NMS 明确拒绝
- 写入前计算源权重和 ONNX SHA-256
- 三个部署文件先 staging，再逐个发布；部分发布失败时从备份回滚，失败前的既有包保持不变

## Runtime data contract

```csharp
public readonly record struct YoloBox(
    float X,
    float Y,
    float Width,
    float Height,
    int ClassId,
    string ClassName,
    float Confidence);

public sealed record YoloOptions(
    float ConfidenceThreshold = 0.25f,
    float IouThreshold = 0.45f,
    int MaxDetections = 300);

public readonly ref struct YoloImage
{
    public YoloImage(ReadOnlySpan<byte> pixels, int width, int height, int stride);
}
```

`YoloImage` 必须验证：

- 宽、高在 1 至 4096
- stride 至少为 `width * 3`
- 像素格式固定为连续 RGB24
- packed extent 不超过已有 ImageView 的 16 MiB 限制

```csharp
public sealed class YoloModel : IDisposable
{
    public static YoloModel Load(string directory, CancellationToken cancellationToken = default);
    public YoloSession CreateSession();
}

public sealed class YoloSession : IDisposable
{
    public IReadOnlyList<YoloBox> Detect(
        in YoloImage image,
        YoloOptions? options = null,
        CancellationToken cancellationToken = default);
}
```

模型关闭后，已有会话仍可运行；最后一个会话释放后归还模型预算。与现有 ONNX 会话一致，每个并发调用使用独立会话，Busy 或重复释放时拒绝重入。

## Preprocessing

每张图片执行以下步骤：

1. 验证宽、高、stride 和像素长度。
2. 使用 letterbox 缩放到模型尺寸；非约束边采用 Python/Ultralytics `round(..., ties-to-even)`，双线性采样采用 OpenCV uint8 固定点权重并逐像素量化为 byte。
3. 记录各轴 reverse scale、左/上 padding；padding 填充与 Ultralytics 官方约定一致，为 `114/255`。
4. 按 R、G、B 通道生成 NCHW FP32 输入。
5. 像素除以 255；首版不支持额外的 mean/std 或用户自定义色彩流水线。
6. 训练或导出模型声明的归一化方式必须写入 `meta.json` 并实现相应解析后，才能改变该约定。
7. 还原框时使用理论 gain 而不是 rounded resize 实际宽高；先按 XYXY 去 padding 和缩放，再分别裁剪到原图边界。

## Raw output decode

首版解码器按输出布局选择器处理：

| Layout | Tensor shape | Decode |
| --- | --- | --- |
| YOLOv8 / YOLO11 | `[1,4+classes,N]` or `[1,N,4+classes]` | `center-x, center-y, width, height + class scores`；取最高类别置信度 |
| YOLOv5 legacy | `[1,5+classes,N]` or `[1,N,5+classes]` | `center-x, center-y, width, height + objectness + class scores`；使用 objectness × 类别分数 |
| YOLOv10 end-to-end | `[1,K,6]` | 明确拒绝；proposal-major `[1,N,6]` 与 2-class raw 输出同形时也保守拒绝 |

解码器必须拒绝：

- 非 FP32 输出
- 非三维输出
- batch 不为 1
- 类别数与 `labels.txt` 不一致
- 非有限坐标或置信度
- 超过模型声明的最大检测数
- 不能唯一识别的输出布局

坐标全部还原到原图像素坐标。不得让 NMS 在 letterbox 坐标系中直接执行后再遗漏 padding 转换。

## Postprocessing

每个候选框先满足：

- confidence >= ConfidenceThreshold
- class id 在 `[0, names.Count)`
- x1 <= x2 且 y1 <= y2
- 置信度为有限 FP32

NMS 按类别独立执行：

1. 按置信度降序排列。
2. 保留最高置信度候选。
3. 计算两个框的面积交并比。
4. 交并比超过 IouThreshold 时抑制候选。
5. 最终按置信度降序输出。
6. 输出数限制为 `MaxDetections`。

首版不合并不同类别的相同框；相同类别的框才参与抑制。

## ONNX compatibility

首版只接受不包含 Ultralytics 内置 NMS 的 detection export。

优先复用现有纯 C# ONNX compiler。必须以真实官方 ONNX 图为准，不能只靠网络文档猜测算子支持。图验收状态：

- YOLO11n 640 static FP32：仅用 `yolo11n.yaml` 合成的未训练图通过 408 节点编译和数值有限性检查，不是模型质量验收
- YOLOv8n 640 static FP32：本机真实训练权重、opset 17、242 节点已通过真实图片重复与 tensor parity 验收
- 用户提供自定义 detection checkpoint：按严格 metadata、shape、布局、大小和 hash 契约加载；没有模型来源就不作质量承诺

如果官方图包含现有 compiler 未支持的算子，需要在 `Runtime.Onnx` 中补充最小 lowering 和执行实现，并加独立数值回归测试。首轮不接入通用 ONNX Runtime 包。

## Web API

首版本地模型不进入现有 catalog/downloader 流程。`Maomi.LLM.Web` 可以增加一个独立的本地模型配置入口：

```text
POST /v1/vision/detect
```

请求仍沿用现有图片 Base64 约定：

```json
{
  "model": "yolo11n",
  "image": "BASE64_IMAGE",
  "confidence": 0.25,
  "iou": 0.45
}
```

响应：

```json
{
  "boxes": [
    {
      "x": 12,
      "y": 20,
      "width": 180,
      "height": 240,
      "classId": 0,
      "className": "person",
      "confidence": 0.92
    }
  ]
}
```

本地目录由配置显式指定，例如：

```text
MAOMI_YOLO_MODEL_DIR=/app/models/yolo
```

目录只检查配置路径本身及其直接子目录；模型通过 `meta.json` 注册，不递归扫描、下载或更新。每个模型有独立 Gate，同一模型并发时额外请求返回 429，已进入的请求各自创建 YOLO session。所有直连子模型共享一个 512 MiB controlled-memory / 4-session admission budget，避免为每个目录创建独立的无限聚合预算。

## Security and integrity

- 模式层只加载本地可信 ONNX
- 加载时必须通过 `meta.json` 中的 ONNX 字节数和 SHA-256 校验
- 标签文件按 UTF-8 有界读取
- 模型文件、标签数、输出类别数必须一致
- `meta.json` 的 opset 必须与实际编译图一致，非默认域 opset 明确拒绝
- 图片有效数据最多沿用现有 4 MiB API 限制和 4096×4096 尺寸限制
- 单次检测候选数设置固定上限，避免解码器分配无限缓冲区
- 所有工作区和模型镜像都计入现有 ModelLoader 生命周期和预算；Web 中的多个本地 YOLO 包共享聚合预算和 scheduler
- 不把源路径、用户机器路径或完整浮点张量写进公开 JSON

## Acceptance criteria

已满足或仍受限的验收状态：

- [x] 无 objectness 与带 objectness 的主要布局在固定 synthetic tensors 上通过 golden test
- [x] Letterbox 使用官方 padding、ties-to-even resize、uint8 bilinear 和理论-gain/XYXY clipping；独立 golden 与真实图片 parity 测试通过
- [x] YOLOv8n 同输入的 Python/ONNX Runtime 和 C# tensor 结果满足 `9.765625e-4` 最大绝对误差
- [x] 官方 YOLOv8n ONNX 在 Windows x64 JIT 上加载并推理；YOLO11n 真实权重未在本机提供
- [x] 每个并发 session 有独立缓冲区，没有跨调用状态串扰；Web 同一模型并发通过 gate 返回 429
- [x] YOLO 默认启用 FP32 AVX2/FMA managed 快路径；同机 640×640 YOLOv8n ONNX p50 从 strict-path 约 `665–670 ms` 降至约 `91–97 ms`，真实框结果仍在冻结验收容差内
- [x] 重复 Dispose、Busy、取消和模型关闭行为通过 Runtime 与 Web 测试
- [x] net8/net9/net10/net11 包、纯 PackageReference consumer 和 win-x64 Native AOT consumer 通过
- [x] Linux、macOS 不作支持承诺；发布声明只覆盖实际验证平台
- [x] 未支持的 segmentation / pose / OBB / 动态 shape / YOLOv10 end-to-end 以明确异常拒绝

## Verification matrix

| 层级 | 已完成验收 |
| --- | --- |
| Export tool | 本地 `.pt` 不存在、任务不是 detect、固定 640/FP32/static/end2end=false、导出失败、staging rollback 和 ONNX graph 校验；未执行任何下载 |
| Preprocess | 官方 `114/255` padding、RGB order、ties-to-even letterbox、uint8 bilinear、理论 gain、XYXY clipping、取消和尺寸边界 |
| Postprocess | confidence、IoU、类别独立 NMS、top-N、NaN/Inf、原图坐标和 NMS 工作预算 |
| ONNX compiler | YOLOv8n 真实图、YOLO11n 合成图、shape 绑定、动态维拒绝、workspace/budget、取消 |
| Session | Busy、Dispose、并发、model close、session close、memory budget 和空闲 session 计数 |
| Package | net8/net9/net10/net11 build/pack、纯 PackageReference consumer、NuGet manifest、win-x64 Native AOT |
| Real model | YOLOv8n bus/zidane 重复结果和 Python tensor parity；YOLO11n 真实权重未提供 |
| Web | 401/400/404/409/429、Base64 decode、local registration、hash failure、同模型 gate、跨模型共享 4-session 预算耗尽返回 429 和 model shutdown |

## Performance benchmark

性能证据使用 Release 构建和本地导出包，不下载权重。基准分别报告预处理、ONNX 图执行、raw 输出后处理/coordinate restore、完整 `Detect`、独立 session 的串行与并发吞吐，并记录设备、SDK/runtime、模型 SHA-256、warmup、iteration、分配字节、working set、p50/p95 和稳定性检查。结果文件写在被 Git 忽略的 `artifacts/yolo-benchmark/`，不会把权重、图片或机器本地张量加入公开补丁。

### Frozen real-model acceptance

`tests/Maomi.LLM.Yolo.Tests/fixtures/yolo-real-model-acceptance.json` is a text-only manifest with the frozen model hashes, input/output shapes, detection options, tolerances, image hashes, tensor parity values and exact box expectations. The accepted model is YOLOv8n from `.pt` SHA-256 `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95`, exported to ONNX SHA-256 `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d`, with input `[1,3,640,640]`, output `[1,84,8400]`, confidence `0.25`, IoU `0.45` and `MaxDetections=300`. Frozen tolerances are `0.001` for each box coordinate, `0.00001` for confidence, input maximum absolute difference `0`, and output maximum absolute difference `0.001`.

| Case | Image | Repeated runs | Boxes | Input mismatch / max abs | Output max abs |
| --- | --- | ---: | ---: | ---: | ---: |
| `bus.png` | 810×1080, SHA-256 `bf5a9f8f6a89bb2ec24dff2121b2614344e76abc8a884bc66a46689ac0ee39c6` | 5 | 5 | 0 / 0 | `0.000579833984375` |
| `zidane.png` | 1280×720, SHA-256 `6c2f6c030c660af02e1827b63e34ecd9045afd4751fd02abb760e06db6bbe7bf` | 5 | 3 | 0 / 0 | `0.0008544921875` |

### Historical strict-path baseline

The pre-fix baseline used the same frozen YOLOv8n package but retained `AllowFp32Accumulation=false`, which also disabled the existing `UsesFp32Fma` graph partitions. On this machine that policy was CPU-cap independent and spent about `661–665 ms` in ONNX convolution per image. This is a regression/before-fix measurement, not the current YOLO default.

| Case | Preprocess mean | ONNX mean | NMS mean | Detect mean / p50 / p95 | CPU cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bus.png` (5 boxes) | `1.84008` | `665.36648` | `0.84818` | `670.32483` / `669.6646` / `673.7927` | 2 |
| `zidane.png` (3 boxes) | `1.434645` | `661.841035` | `0.71592` | `663.00613` / `662.25` / `667.4416` | 2 |

### Current managed CPU fast path

YOLO now enables `CpuKernelOptions.AllowFp32Accumulation=true` while other ONNX consumers retain their existing default. The benchmark records backend, kernel mode, FP32 policy and FMA policy in JSON. The complete Release run used `Microsoft Windows 10.0.26300`, `X64`, `win-x64`, `.NET 11.0.0`, 20 logical processors, 4-CPU cap, 3 warmups, 20 measured calls and 10 calls per concurrency worker. The Git-ignored `artifacts/yolo-benchmark/managed-fast-v1.json` SHA-256 is `ee9f8fe22bdc6349fa03ceaeae2abb968dd18560fce27395c844a68fa04ac9a3`.

| Case | Preprocess mean | ONNX mean | NMS mean | Detect mean / p50 / p95 | Serial / 2-session ops/s | B/op |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bus.png` (5 boxes) | `1.867` | `90.650` | `0.863` | `99.560` / `92.077` / `135.820` | `10.66` / `17.82` | 184 |
| `zidane.png` (3 boxes) | `1.453` | `89.706` | `0.716` | `89.602` / `89.749` / `90.745` | `10.61` / `18.68` | 120 |

Both images pass all 98 exact repeated checks. The managed fast path is roughly `7.3×` faster than the strict path in ONNX execution. Two independent sessions improve aggregate throughput to about `18 ops/s`, but do not lower single-frame latency. It is therefore still below stable 25–30 FPS 640×640 video throughput.

### Same-machine ORT comparison

For the identical YOLOv8n ONNX, input tensor and machine, an independent ONNX Runtime 1.20.1 CPU-only baseline measured `76.4 ms` with 1 thread, `40.4 ms` with 2, `23.0 ms` with 4, `20.4 ms` with 8 and `18.1 ms` with 14. Ultralytics over ORT reported about `40 ms` for preprocess + inference + postprocess with 2 threads; two independent ORT sessions delivered about `47.4 ops/s`. These results identify the model compiler as the remaining bottleneck, not preprocessing (`~1.8 ms`) or NMS (`~0.8 ms`). They are comparison evidence only: the current `Maomi.LLM.Runtime.Vision.Yolo` package has no ONNX Runtime dependency and remains pure C#/Native AOT compatible. The machine has an RTX 4060 Ti, but its installed PyTorch is `2.6.0+cpu`; official GPU claims are therefore not a CPU-to-CPU comparison, and CUDA/DirectML/TensorRT are not declared supported here.
