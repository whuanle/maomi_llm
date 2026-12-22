# JevOS v4 Q8_0 和 Q4_K_M 基准

`--model` 指定 GGUF 文件。基准先用各包的 `JevOsRuntime.ModelSha256` 识别已知权重，其余文件读 GGUF 的 `general.file_type`。所选包的适配器随后校验模型结构，计时报告记录对应 DLL 的 SHA-256。

| v4 权重 | 模型包 |
|---|---|
| Q8_0 | `Maomi.LLM.Runtime.Jev.JevOS` |
| Q4_K_M | `Maomi.LLM.Runtime.Jev.JevOS.Q4` |

从仓库根目录执行，使用独立产物目录避免其他会话锁住共享 bin。

```powershell
dotnet build benchmarks/Maomi.LLM.JevOS.Benchmarks -c Release --artifacts-path artifacts/jevos-bench-build
dotnet artifacts/jevos-bench-build/bin/Maomi.LLM.JevOS.Benchmarks/release/Maomi.LLM.JevOS.Benchmarks.dll --model G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf --mode auto --threads 1 --sessions 1 --iterations 3 --warmup 1 --json artifacts/jevos-ben.json
dotnet artifacts/jevos-bench-build/bin/Maomi.LLM.JevOS.Benchmarks/release/Maomi.LLM.JevOS.Benchmarks.dll --model G:/models/maomi-bench/jevos-v4/jevos-v4-q4_k_m.gguf --mode auto --threads 1 --sessions 1 --iterations 3 --warmup 1 --json artifacts/jevos-q4-ben.json
```

每个选项均需一个值。支持 `--model`、必需的 `--json`、`--mode scalar|auto|avx2`、`--threads 1..16`、`--sessions 1..4`、`--iterations 1..100`、`--warmup 0..100`、`--evidence`、`--question`、`--api sync|task`。默认输入 `Hello.` / `Is this a greeting?`，共 19 tokens。`threads` 是各会话共享的 CPU 并行预算。默认 sync 调用同步入口，task 直接提交任务并等待完成。

每个新进程记录 SHA 后 Inspect/Load、创建真实 session、单独首推理、指定 warmup，再执行实际推理。多个session共享一个Core runtime，worker数为min(threads,sessions)；scratch归Core worker，不归空闲session。退出前全部join并释放。需要可复现 JIT 策略时仅为当前进程设置 `DOTNET_TieredCompilation=0`，随后恢复，JSON记录实际值。`sessionsControlledBytes`现在是首次推理前的runtime/空闲session额度，scratch及operation峰值另看high-water；不能与旧“每session常驻arena”列直接比较为总内存下降。

报告保留：checkpoint/字节/SHA、实际Core/module DLL SHA、runtime/OS/CPU逻辑数、输入与token数、请求ISA/实际prepared dispatch/FMA、实际算术、threads/sessions/warmup/次数、各次原始延迟和p50/p95/p99、吞吐、managed allocation、CPU/RSS/private、模型/session受控账本和释放后四计数、实际答案logits/P。AOT无DLL时二进制manifest另记，DLL SHA为空不冒充JIT版本。

模型包分别实现各自的投影和注意力路径。模型校验失败时报告 `executed=false`，退出码为 3。参数或 I/O 异常的退出码为 2。

SHA读取会温热OS缓存；load不含SHA和session创建。首推理包括首次页面触达/JIT。热请求包括tokenizer、调度及结果快照；分配包括测试task/answer容器。CPU计时覆盖load、session、首步、warmup和测量整个阶段。RSS包括CLR、metadata、arena与触达映射页；controlled bytes不能当作RSS。少量样本的p95/p99只是样本顺序统计，不是高置信尾延迟。

本工作站同时存在其他模型/构建/soak负载，不声明隔离容量或稳定提速。性能数据必须与数字/任务质量门分别说明；本ben不使用OpenVINO、llama.cpp、Python或其他后端运行模型。

数值/兼容性验收：[协议](../../docs/models/jevos-v4-reference.md)、[专项测试入口](../../tests/Maomi.LLM.JevOS.Tests/README.md)。

迁移前后同输入、1warmup/3样本、同步与任务入口的实际数据和分配变化见迁移报告（本地资料）。旧二进制与报告保留在本轮独立产物目录。Core在本轮并发期间调整了scratch维护：早期构建的自动Submit维护释放空闲scratch，最终ben构建复用worker scratch；分别记录实际Core SHA，不能混用。当前program仍对tokenizer任务声明最大scratch，且每个step由Core清零。这些开销必须计入结果，不能只报告空闲session变小。
