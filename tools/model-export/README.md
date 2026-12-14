# JEV 固定参考 GGUF 导出工具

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
