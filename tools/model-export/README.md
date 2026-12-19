# JEV 固定参考 GGUF 导出工具

## YOLO `.pt` 转 ONNX

完整方案与任务证据见 [YOLO 支持设计](../../docs/models/yolo-detection-support.md) 和 [YOLO 实施计划](../../docs/superpowers/plans/2026-12-19-yolo-detection-support.md)。

`export_yolo_onnx.py` 将本地 Ultralytics YOLO 检测权重导出为 ONNX。工具只读取现有本机文件，不下载模型、不接受 `yolo11n.pt` 等远程模型名。首版只支持 detection checkpoint，不支持 segmentation、pose、OBB 或 classification。

运行前需要已安装导出环境：

```powershell
python -m pip install ultralytics onnx
```

从仓库根目录执行：

```powershell
python tools/model-export/export_yolo_onnx.py --input C:\models\yolo11n.pt
python tools/model-export/export_yolo_onnx.py --input C:\models\my-yolo.pt --output-dir C:\models\maomi-yolo --imgsz 640 --opset 17
```

Maomi Runtime 首版只接受默认域 opset 11–17、静态 `[1,3,640,640]` FP32、`end2end=False` 且未启用 Ultralytics 内置 NMS 的 detection export。工具会在导出前拒绝 opset 11–17 之外的值以及 `--imgsz` 非 640、`--dynamic`、`--half`、`--end2end` 和 `--nms`；这些参数不会生成一个 Runtime 尚未声明支持的包。

默认把模型写入输入文件旁的 `<文件名>-onnx/`，例如 `yolo11n.pt` 会生成：

```text
yolo11n-onnx/
├── yolo11n.onnx
├── labels.txt
└── meta.json
```

`meta.json` 固定记录模型任务、类别名、源权重摘要、ONNX 摘要、输入输出形状、导出参数和软件版本。导出过程使用临时目录；类别索引和名称、ONNX input/output、FP32、静态 640×640、唯一默认域 opset、opset 一致性、检测输出布局和任务/导出参数会在发布前验证。`onnx`、`labels.txt`、`meta.json` 三个文件先 staging；验证失败、导出失败或部分 replacement 失败时会恢复既有目标。导出的原始检测张量不包含 Ultralytics 端内置 NMS，由 C# Runtime 后续执行类别置信度筛选和 NMS。

该工具不替用户取得或核验 `.pt` 模型的许可证。分发 ONNX 时应保留原模型许可证及相应来源声明。

PP-OCRv4 detector 的 v2 空 ROI 表示修复、独立读回及新旧资产边界见 [OCR-DET-V2-OFFLINE.md](OCR-DET-V2-OFFLINE.md)。原 v1 研究文件保留；Runtime GGUF 正维规则保持严格。

MiniLM F32/F16/标准 Q8_0 的独立离线入口、精确依赖锁、源文件固定 revision/hash 路线及逐张量读回见 [MINILM-OFFLINE.md](MINILM-OFFLINE.md)。该工具不依赖本页的纯标准库 JEV writer。

`export_jev_gguf.py` 仅转换项目已保存的 llm.asm 固定参考模型。它使用 Python 标准库，无 numpy、gguf 或 Runtime 依赖；Python 仅用于离线导出，不进入 C# 运行时。

从仓库根目录执行：

```powershell
python -m unittest discover -s tools/model-export -p test_export_jev_gguf.py
python tools/model-export/export_jev_gguf.py --input tests/fixtures/jev/ebpf_jev_model.bin --output tests/fixtures/jev/maomi-jev-reference.gguf --manifest tests/fixtures/jev/export-manifest.json
```

输入要求恰好 21,280 字节，uint32 小端 magic 为 `0x4A455631`（物理字节 `31 56 45 4A`），三项移位不超过 30，且 SHA-256 为 `AFA761AC56556F1B3D185417198861FA2DF32CFA1D92EC7594D31B9662440313`。工具只读取至多 21,281 字节再检查长度；即使模型结构类似，其他摘要也会拒绝。本工具没有通用模型转换能力。

输入、输出与清单经规范化后必须为三个不同文件，也检查现有硬链接身份。输出父目录必须存在。全部输入验证和两个输出的内存构造在写目标前完成；每份输出先写同目录独占临时文件并 flush/fsync，然后逐个 replace。验证失败、暂存失败或首次 replace 失败会保留已有目标；清理仅删除本次创建的临时文件。两次 replace **不构成跨文件原子事务**：若 GGUF 已发布而清单 replace 失败，退出码为 1，明确报告 `GGUF published; manifest was not published`，保留已有清单，需修复文件访问问题后重跑。只有两次替换均完成才输出成功。不要在导出过程中修改路径、链接或输入文件。

GGUF v3 / little endian / single file，alignment 显式写为 32。metadata 与六个 tensor 的顺序固定；所有 padding 为零；GGUF 不含时间戳或机器路径。同一输入产生相同 GGUF 字节。I8=24 和 I32=26 是标准 GGML 存储类型，I8 直接复制补码位模式，没有重新量化。原 U8 LUT 的 256 个值扩为 1,024 字节小端 I32；未使用自定义 U8 类型，也未伪造 `general.quantization_version`。

完整字段、摘要、源范围和数学契约见 [参考模型文档](../../docs/models/jev-reference.md)，机器清单见 [export-manifest.json](../../tests/fixtures/jev/export-manifest.json)。清单记录源提交和上游路径；本地 provenance/许可文件引用按提交的 `tests/fixtures/jev/` 布局解析。导出到其他位置时，分发者应一并保留这些来源和 MIT 通知。

测试中的 GGUF 解析器独立读取线格式，不调用生产 writer 来解释输出；覆盖所有 tensor bytes、逐 I32 LUT、typed metadata、排序、padding、重跑一致、长度和摘要、非法 magic/shift、有界读取、规范化/硬链接碰撞，以及暂存和两个 replace 的失败清理。开发交叉验证另使用隔离的官方 `gguf==0.19.0` reader；它不属于 exporter 的 imports 或运行依赖。

Quality follow-up: integrity guards in the maintained OCR exporter/readback/trace tools and MiniLM readback verifier now use explicit exceptions, so `-O`/`PYTHONOPTIMIZE` cannot disable source pins, metadata or tensor-bit validation. Regression command (pinned GGUF/NumPy environment; trace guard tests use the existing ONNX environment):

```powershell
& artifacts/p4-d2/venv/Scripts/python.exe tools/model-export/test_ocr_tool_integrity.py
```

It tests valid exports/readbacks and corrupt source/derived tensor payloads under normal Python, `-O` and `PYTHONOPTIMIZE=1`, including a corrupt derived OCR GGUF with a test-local updated self hash. All writes use temporary copies. The explicit-failure convention also applies to future export/readback tools. Historical normal-Python E/D2 results are retained; superseding tool hashes and optimization-mode evidence are recorded in `artifacts/p5-e/tool-integrity-fix/REPORT.md`.
