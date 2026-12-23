# JevOS 专项验收

Q8_0 的 `--suite v4-int8` 和 `--suite v5-int8` 验证单线程按需打包、四线程预打包、批量与单题一致性、临界判定复算、1 和 512 token 边界、固定头缓存、内存预算和指令集拒绝。可传入对应模型的 `--reference` 和 `--json` 比较独立参考。将下列命令中的文件路径改为本地权重目录。

```powershell
dotnet run -c Release --project tests/Maomi.LLM.JevOS.Tests -- --suite v4-int8 --model G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf
dotnet run -c Release --project tests/Maomi.LLM.JevOS.Tests -- --suite v5-int8 --model G:/models/maomi-bench/jevos-v5/jevos-v5-q8_0.gguf
```

端到端测试使用模型包的公开会话。v4 Q8_0 和 v4 Q4_K_M 各自编译同一组公开 API 测试，按模型文件长度和 SHA-256 选择对应的测试入口。独立的 `kernels` 测试链接两个包的实际 Q8、Q4_K、Q6_K 解码代码，无需加载权重。

```powershell
dotnet build tests/Maomi.LLM.JevOS.Tests -c Release --artifacts-path artifacts/jevos-test-build
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite profiles
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite kernels
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite prefix-long
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite tokenizer
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite reference --reference artifacts/jevos-reference/reference-full.json --json artifacts/jevos-reference/numeric.json
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite decisions
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite resources
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite compatibility
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite inference
$q4 = 'G:/models/maomi-bench/jevos-v4/jevos-v4-q4_k_m.gguf'
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --model $q4 --suite inference
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --model $q4 --suite reference-parallel
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --model $q4 --suite int8
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --model $q4 --suite int8 --reference artifacts/jevos-reference/reference-q4.json --json artifacts/jevos-test-build/int8-results.json
```

`--suite int8` 默认使用 v4 Q4_K_M 权重，分别验证单线程和四线程、批处理重排、共享候选前缀、取消重试、资源释放，以及同一模型上普通会话和 INT8 会话的并发隔离。启用 INT8 需 .NET 10 及以上版本、AVX2、AVX-VNNI 和 FMA。硬件缺少必要指令时，测试验证三个公开入口抛出 `PlatformNotSupportedException` 后结束。可在单独的进程中设置 `DOTNET_EnableAVXVNNI=0` 验证此分支。

传入 `--reference` 可逐条核对独立 Python 参考的输入 token，统计 INT8 最大 logit 误差、最大和平均概率绝对误差、以 0.5 为阈值的二元判定翻转数。`--json` 保存每题的结果与误差。INT8 的误差统计用于评估激活量化的影响，普通 Q4 路径仍按 `reference-parallel` 原有阈值验收。

`--suite profiles` 检查 v4 Q8、v4 Q4 和 v5 Q8 各自的 Inspect 和 Load。三个包均应接受各自权重，拒绝另外两个文件并释放资源。默认权重根目录为 `G:/models/maomi-bench`，显式指定 `--model` 时以权重文件目录的父目录为根目录。

`--suite all` 顺序运行 kernels、smoke、tokenizer、reference、decisions、resources 和 compatibility。`--suite inference` 单独检查队列、取消、并发以及 Choose 和 Score 与逐条推理的概率一致性。`--suite prefix-long` 单独验证公共前缀超过缓存上限时的完整计算。默认 `--model` 是 `G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf`。模型测试先检查真实文件完整 SHA。`--json` 保存数值参考结果。

独立Python参考准备（只在开发期使用，不随runtime发布）：

```powershell
& artifacts/community-reference/venv/Scripts/python.exe tools/jevos-reference/tokenizer_generate.py
& artifacts/community-reference/venv/Scripts/python.exe tools/jevos-reference/freeze.py --corpus --output artifacts/jevos-reference/reference-full.json
& artifacts/community-reference/venv/Scripts/python.exe tools/jevos-reference/decision_freeze.py
& artifacts/community-reference/venv/Scripts/python.exe tools/jevos-reference/freeze.py --q4 --corpus
& artifacts/community-reference/venv/Scripts/python.exe tools/jevos-reference/decision_freeze.py --q4
```

需要 Python3.12 / PyTorch / NumPy / tokenizers / gguf==0.19.0，固定原始文件和上游source资产见 [协议](../../docs/models/jevos-v4-reference.md)。不能用C#结果回写参考。`tokenizer_generate.py`固定Unicode表/HF参考，上游3054摘要对齐后保存范围内fixture；原始超长输入不删成假通过，而以本模块limit明确拒绝。

reference门固定embedding/hidden/cosine/logit/P阈值；60个原始决策展开156个binary，加5个probe共161。决策最终分布门使用真实Choose/Score公开入口（中英文、score、scale重排、tie），PAV/zero-sum/first-max数学边界用独立NumPy期望。纯概率工厂处理模型分批结果，不向推理注入state。

compatibility创建一份自己的临时完整副本，逐项patch并finally还原；从不改原模型。断言模型/版本/prompt、shape/quant/type/未知配置、tokenizer摘要、Q4/事件JEV、预算、取消、NaN常量、损坏/缺失/截断的精确诊断和四项计数归零，验证原始SHA和独占重开。没有新增Core故障注入钩子；没有执行可选Q8 scale NaN推理故障注入。

resource门覆盖预取消/执行中取消及重试、非法token、byte/token limit、budget拒绝、旧session跨owner关闭、新session拒绝、重复Dispose和拒绝已关闭session。由于Core可并行演进，资格始终记录实际Core/module DLL SHA；一个新Core构建通过不自动继承旧资格。

`inference` 是独立公开消费者专项：双会话真实独立参考结果/TaskId/事件归属、实际CPU并发、无旧session双重计费、排队Busy/取消/超时及恢复、真实程序异常后的worker恢复、token span快照/输入额度、diagnostic快照、执行取消/超时、关闭join与共享scheduler所有权、scratch预算失败恢复。真实Choose/Score在一个worker上交替yield，各自只提交一次、只增加一次会话版本，没有嵌套子任务。最终四项资源计数归零。原decisions门继续通过同步公开Choose/Score验证独立NumPy期望，不用概率工厂代替模型组合验收。

迁移后resource门将原“创建session预留完整workspace”的断言移到任务scratch准入，并保留零剩余额度时的runtime构造拒绝。没有放宽任何token、数值、决策或最终资源阈值；原断言失败日志保存在迁移产物中。

本轮独立构建根目录为 `artifacts/jevos-inference-migration/20261209-01a25920/`。Windows x64 AOT使用：

```powershell
dotnet publish tests/Maomi.LLM.JevOS.Tests -c Release -r win-x64 -p:PublishAot=true -p:OS=Windows_NT -p:IlcInstructionSet=avx2 -p:NuGetAudit=false --artifacts-path artifacts/jevos-inference-migration/20261209-01a25920/aot-final-build -o artifacts/jevos-inference-migration/20261209-01a25920/aot-final
artifacts/jevos-inference-migration/20261209-01a25920/aot-final/Maomi.LLM.JevOS.Tests.exe --suite inference
```

`avx2`目标需要对应Windows x64 CPU；不把这次结果宣称为便携ISA或Linux资格。实际完整命令、SHA、AOT执行结果见迁移报告（本地资料）。并发会话请始终更换本会话专属 `--artifacts-path`。
