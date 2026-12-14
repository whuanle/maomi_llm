# JevOS 专项验收

端到端测试使用模型包的公开会话。独立的 `kernels` 测试通过源码链接检查私有 Q8 解码器，无需加载权重。

```powershell
dotnet build tests/Maomi.LLM.JevOS.Tests -c Release --artifacts-path artifacts/jevos-test-build
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite kernels
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite prefix-long
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite tokenizer
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite reference --reference artifacts/jevos-reference/reference-full.json --json artifacts/jevos-reference/numeric.json
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite decisions
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite resources
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite compatibility
dotnet artifacts/jevos-test-build/bin/Maomi.LLM.JevOS.Tests/release/Maomi.LLM.JevOS.Tests.dll --suite inference
```

`--suite all` 顺序运行 kernels、smoke、tokenizer、reference、decisions、resources 和 compatibility。`--suite inference` 单独检查队列、取消、并发以及 Choose 和 Score 与逐条推理的概率一致性。`--suite prefix-long` 单独验证公共前缀超过缓存上限时的完整计算。默认 `--model` 是 `G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf`。模型测试先检查真实文件完整 SHA。`--json` 保存数值参考结果。

独立Python参考准备（只在开发期使用，不随runtime发布）：

```powershell
& artifacts/community-reference/venv/Scripts/python.exe tools/jevos-reference/tokenizer_generate.py
& artifacts/community-reference/venv/Scripts/python.exe tools/jevos-reference/freeze.py --corpus --output artifacts/jevos-reference/reference-full.json
& artifacts/community-reference/venv/Scripts/python.exe tools/jevos-reference/decision_freeze.py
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
