# OCR 工程验证

[第四轮](../fourth/README.md)增加 321 个填充边界、完整概率会话与复用 RGB 的验证。当前集成矩阵中的 QuickStart 分两次运行，分别验证页面链路与调用者提供的缓冲区。

下面的历史数据来自首轮。当前模型清单按当前工作树中实际存在的项目生成。专用包还需在常规矩阵之后运行 `python benchmarks/OcrCpu/validation/specialized.py --name check1`，再加 `--aot` 验证 NativeAOT。见[第二轮报告](../specialized/README.md)。

从仓库根目录运行。构建、打包、进程启动与性能采样分时执行。所有构建输出和本地包源位于 `artifacts/ocr-cpu/validation/<name>`。每次修改模型代码后换一个新的 `--name`，便于区分结果，也能防止 NuGet 复用旧包。

```powershell
python benchmarks/OcrCpu/validation/assets.py
python benchmarks/OcrCpu/validation/validate.py all --name check1
python benchmarks/OcrCpu/validation/report.py --name check1
```

`assets.py` 只读原仓的模型和参考输出，校验当前目录 `src/Maomi.LLM.Models/catalog.json` 中的 OCR Ready 条目、4 份转换 GGUF 和回归像素。生成 `models.json` 和由仓库样图转换的 `page.rgb`。读取缓存时要求目录结构完整，脚本不会下载或重新分发权重。运行需要 Python 3.11 及以上和 Pillow。Pleias 验证额外使用装有官方 `pleias-ocr` 2.1.1 的 Python 解释器。其子进程使用 ONNX Runtime，和原生 C# OCR 的计时范围不同。

可以通过环境变量覆盖这台开发机的默认路径。

| 变量 | 默认值 | 需要的内容 |
|---|---|---|
| OCR_ORIGINAL | 当前仓库旁的 maomi_llm | `artifacts/models/gguf` 和 `artifacts/model-research/ocr` |
| OCR_CATALOG | 原仓的 `artifacts/ocr-article-463f4eee/OcrDemo/models` | ModelDownloader 目录，父目录另有 agenda.png 和 line-0.png |
| OCR_BENCH | `G:/models/maomi-bench` | PP-OCRv3 英文、中文及 v5 Mobile 的 `model-f32.gguf` |
| OCR_PYTHON | `%TEMP%/maomi-pleias-bench-venv/Scripts/python.exe` | 用于 Pleias 和 Pleias Extended 的 ONNX CPU worker |

完整验证可分阶段执行，依次运行以下命令。

```powershell
$v = "benchmarks/OcrCpu/validation/validate.py"
python $v build pack --name check1
python $v consumers fallback --name check1
python $v integration --name check1
python $v aot --name check1
```

- build 和 pack 在独立输出目录编译 14 个项目的 .NET 8、9、10、11 Debug 与 Release，再将 Release 打包到本地 feed。读取每份 nupkg 核对 DLL 布局和项目间精确版本依赖。
- consumers 单独生成 6 个包消费者。每个只声明一个模型包，使用本轮私有包源和缓存。另从本机 NuGet 缓存镜像微软 SDK 引用、运行时和编译器包到 sdk-feed，避免从公网还原模型包。对照消费端 DLL 与 Release 构建的 SHA-256。v4 同时验证 Load 和 LoadFp32，逐字符 ID 须相同并验证选中概率的最大绝对差不超过 0.0001。每个家族使用一个模型跑 4 个目标框架，.NET 11 额外遍历所有受对应模型包公开入口支持的资产。早期 v3、v4、v5 及 Tiny 的原始 ONNX 使用其他入口，仅校验文件身份。其他资产包括 GGUF F32、GGUF F16、Safetensors、Small/Medium ONNX、Tiny/Small 检测、Indra、Pleias 及 Extended。每次检查默认加载、推理、释放两次，可传 `--repeats 5`。结果为一张样图的功能验证。
- fallback 对 PP-OCRv3 中文、v4、v5 和 v6 Tiny GGUF 分三种配置关掉 AVX2、AVX 与 FMA、全部硬件内在函数。该机 .NET 11 单独设置 DOTNET_EnableFMA=0 后 Fma.IsSupported 仍为 true，因此 nofma 配置同时禁用 AVX，不单独归因于 FMA。进程先断言 ISA 已禁用，再与 .NET 11 默认输出配对。文本要求完全一致，v4 置信度差上限 0.0001。其他模型记录实际置信度差。检测和文档模型不在此项内。
- integration 执行现有 Runtime 全套、ocr-plans、ocr-graphs、ocr-rec、公开消费者、v6-page、Indra 真权重测试与 Pleias 协议测试。使用真实静态图和像素的逐值误差门槛由已有测试定义。
- aot 用 .NET 11 发布 Windows x64 AVX2 自包含 NativeAOT v4 包消费者，与 JIT 结果比对。需要本机原生工具链和 AOT runtime packs。

`commands.jsonl` 记录每步命令、环境覆盖、退出码与耗时，逐项日志与结果 JSON 放在同一目录。打包和发布均只写入本地，未执行远端推送。原始权重的许可与使用范围以各发布方为准，摘要校验只验证文件身份。
