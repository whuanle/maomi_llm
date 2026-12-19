# 全模型基准

`run-final.ps1` 是统一入口。它先从 `benchmark_cases()` 动态生成 profile、实际输入和 suite 覆盖清单，再串行运行核心非 OCR 配置、额外格式探针、v3–v6 OCR、v5/v6 SimdPaddleOCR 交替配对、v5/v6 ONNX 路径，以及插桩节点剖析。每个 `(配置, 1/4 路)` 都使用独立进程，运行中不会启动并发 benchmark。商业 OXR 及其依赖从执行、盘点和报告中排除；IndexTranslate 因用户明确排除（模型过大）而不进入本轮 profile，产品源码与测试不受影响。

建议先只生成带 SHA-256 的输入清单并检查状态；这一步不会重新下载或复制权重：

```powershell
python -B benchmarks/native-survey/coverage_inventory.py `
  --models G:\models\maomi-bench `
  --v5 G:\models\maomi-bench\pp-ocrv5-mobile-rec-onnx `
  --v6 artifacts/ocr-cpu-1212/assets/v6 `
  --hash --output artifacts/coverage-inventory.json
```

清单要求所有动态选择的 profiles 和 inputs 均为 `present`，具体计数写入 `coverage-inventory.json`。IndexTranslate 在 `not_in_current_run` 中固定记录为 `user-excluded-model-too-large`。v5/v6 的 Maomi GGUF 记录为 ONNX 源模型的转换产物，Simd/ONNX 输入单独保留目录 lineage。v6 的目录映射只使用 `pp-ocrv6-tiny-rec`，不会把不同 SHA 的 GGUF 假冒成目录中的 F32 文件。任何仍声称 `catalog-source` 但不匹配目录 SHA-256 的输入都会拒绝运行。

然后运行完整测试：

```powershell
pwsh -File benchmarks/native-survey/run-final.ps1 `
  -Output artifacts/bench-final-20261218/final `
  -ReportOutput docs/benchmarks/performance-final-2026-12-18 `
  -Models G:\models\maomi-bench `
  -SimdRoot F:\workspace\SimdPaddleOCR `
  -SimdReferenceDir artifacts\bench-harness-check\bin\Maomi.LLM.Ocr.CpuComparison\release `
  -CorpusDir artifacts\bench-final-20261218\ocr-fp32\data `
  -V5 G:\models\maomi-bench\pp-ocrv5-mobile-rec-onnx `
  -V6 artifacts/ocr-cpu-1212/assets/v6
```

两个输出目录都必须尚不存在。`run-final.ps1` 会在 benchmark 根重新生成 `$root/coverage-inventory.json`，最终汇总阶段会逐项重算路径、字节数和 SHA-256；任何 profile、输入或哈希漂移都会拒绝生成报告。OCR 阶段先从 `CorpusDir` 复制并逐行校验固定 176 条 RGB24 语料，将 v5/v6 字典固定为 measurement 内的 `dict.txt` 和 `dict-v6.txt`；后续 paired、ONNX、节点与原生 OCR 阶段只读取该份 measurement，不从 `SimdRoot` 读取样图、测试图或 `ppocr_keys`。源码 worktree 身份在所有阶段前后各锁定一次；每个进程实际使用的 benchmark、Runtime 和 pinned Simd 程序集也在进程前后校验。若省略 `-SimdReferenceDir`，脚本会优先自动采用仓库内固定 DLL 目录，否则只允许构建输入干净的 Simd 源码 checkout。

报告记录冷加载、首次请求、热推理 P50/P95/P99、吞吐、逻辑 CPU、亲和、CPU 时间、GPU 探针状态、RSS、private、托管分配、受控内存和 1/4 路缩放；每条结果保留真实请求数、模型哈希、程序集哈希和输出 SHA-256。OCR 的 P50/P95/P99 pool 所有 trial 的请求样本，不再对每轮百分位再取中位数。RSS/private/GPU 标为 50/500 ms 外部采样峰值，不伪装成连续峰值；GPU 不可用时保留 `null` 和探针状态，绝不写成零。节点报告进一步拆分卷积、CTC projection、预处理、快照和 workspace clear。所有 benchmark 请求仍通过独立进程执行，整套步骤严格串行。`docs/benchmarks/` 是本仓库的本地资料；脚本不会读取或修改独立的 `maomi-docs` 仓库。

`-SimdReferenceDir` 用于普通计时阶段加载经过固定 commit 与 SHA-256 校验的预编译 SimdPaddleOCR DLL。源码模式只拒绝影响构建的 `src`/工程配置/submodule 变动，与 benchmark 无关的 dirty 文件不会阻断。pinned 模式的节点阶段仍会按 `profile_nodes.py --maomi-only` 插桩并重新编译 Maomi，但只运行 v5/v6 的 Maomi 节点剖析；Simd 继续使用既有固定 DLL 完成普通计时，不生成伪造的 Simd 节点数据。`ocr-nodes/unsupported.json` 明确记录 Simd 节点剖析不支持，`groups.csv` 保留已完成的 Maomi-only 结果，最终报告记录为 `partial`。移除 `-SimdReferenceDir` 后，节点阶段才同时插桩并运行 Maomi 与 Simd 源码。

可单独复跑各阶段：

```powershell
pwsh -File benchmarks/native-survey/isolated.ps1 -Output artifacts/nonocr-new -Models G:\models\maomi-bench
pwsh -File benchmarks/native-survey/run-extra.ps1 -Output artifacts/extra-new -Models G:\models\maomi-bench
python -B benchmarks/native-survey/summarize-final.py artifacts/bench-final-20261218/final docs/benchmarks/performance-final-2026-12-18
```

汇总器固定读取 benchmark 根的 `coverage-inventory.json`，并要求最终输出位于当前仓库的 `docs/benchmarks/<新目录>`。额外格式探针要求 DocTR 的双向 LSTM、HardSwish 和 ConstantOfShape 路径与其它模型一样全部成功；任何失败、模型遗漏、lane 缺失、输出漂移或资源字段缺失都会终止汇总。

最终目录中的数据文件：

- `nonocr.csv`、`extra.csv`：GGUF/Safetensors/ONNX 的加载、首请求、热推理、CPU、分配和进程资源；额外格式 profile 全部可执行。
- `ocr.csv`、`ocr-quality.csv`、`onnx.csv`：v3–v6 OCR、v5/v6 Simd 和 ONNX 路径的性能与输出一致性。
- `coverage.json`、`coverage-inventory.json`：目录选择、profile/input 覆盖、格式、来源和执行状态。
- `metrics-contract.json`：请求样本、load/first/hot、CPU、内存、GPU 和输出哈希的统一口径。
- `provenance.json`：源码补丁 ID、Maomi/Simd 分开的输入路径与哈希、Simd 源码/子模块/程序集来源。
- `ocr-paired/corpus-provenance.json`：固定语料来源、176 行/RGB 文件数量、字节数、两份字典哈希及 v6 字典物化来源。
- `ocr-nodes.csv` / `ocr-nodes-status.json`：源码插桩节点耗时；pinned 模式包含 Maomi 结果和明确的 Simd unsupported 状态。
