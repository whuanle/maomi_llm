# JEV 加载验证与 ben 基准

此入口只依赖 `Maomi.LLM.Runtime.Jev → Maomi.LLM.Runtime`，复用通用 ben 的计时实现，不引用 OCR、Translation 或 Embedding 模块。支持当前 `maomijev / jev.int8-recurrent.v1` 事件模型。JevOS、JevEmbed 是另外的文本模型，名称包含 Jev 不代表此模块可以运行。

从仓库根目录执行：

```powershell
dotnet build benchmarks/Maomi.LLM.Jev.Benchmarks -c Release
dotnet run --project benchmarks/Maomi.LLM.Jev.Benchmarks -c Release --no-build -- --jev-compatibility G:/models/maomi-bench/maomi-jev-reference/maomi-jev-reference.gguf --expect supported --json artifacts/jev-compat.json
dotnet run --project benchmarks/Maomi.LLM.Jev.Benchmarks -c Release --no-build -- --provider jev --model G:/models/maomi-bench/maomi-jev-reference/maomi-jev-reference.gguf --mode auto --threads 1 --sessions 1 --duration-ms 2000 --warmup 256 --json artifacts/jev-bench.json
python -m unittest discover -s tools/model-bench -p test_jev_cli.py -v
python tools/model-bench/validate_jev.py --model-root G:/models/maomi-bench --output artifacts/jev-loading --download-q4
```

最后一条运行完整本地矩阵：验证固定文件摘要，将仓库原参考模型原样复制到指定模型根目录，验证 5 个模型文件的 7 种加载配置，再运行 48 次基准。`--download-q4` 只获取已固定 revision/官方摘要的 JevOS Q4；已有正确文件直接复用。目录需已有 `catalog.lock.json` 与对应 checkpoint，来源见 `tools/model-bench/catalog.json`。工具不覆盖已有摘要不符的模型。

`--jev-compatibility` 实际调用 Inspect 和 Load；加载成功再创建 session，检查 reset、UTF-8/string 一致性、取消不修改状态、会话独立性，并测首步与 4096 次热推理。`--metadata-mb` 默认为 16，可设置为 1..512；实测使用 256 以暴露 JevOS 被默认 metadata 限制遮住的架构/类型障碍。全程只注册 `JevRuntime.Adapter`。

兼容性命令退出码：0 表示符合显式 `--expect supported|rejected`；3 表示不符合；2 表示参数或文件访问失败。`rejected` 只接受有效 GGUF 的明确架构/schema/profile/type 拒绝，不能让缺失、截断、错误 magic 或预算不足文件变成通过。

批量脚本对所有模型均请求 `supported`，社区模型的退出 3 和 `passed=false` 原样保留。批量脚本默认退出 0 仅表示当前验证矩阵完整执行；`summary.json` 的 `allModelsExecutable=false` 表示实际兼容性缺口。加 `--require-all` 后，存在任何不能执行的模型时退出 3，适合 CI 支持门禁。重复次数默认 3，可用 `--repeats 1..10`；每次计时默认 1000ms，可用 `--duration-ms 100..60000`。

性能 provider：`jev` 包含文件名 embedding、状态更新和结果快照；`load` 包含解析/验证、映射和释放；`cancel` 测预取消入口。计时协议与其他 kernel provider 见[通用 ben 说明](../Maomi.LLM.Benchmarks/README.md)。矩阵为 scalar/auto × threads 1/4 × sessions 1/4 × load/jev × 3 次，每个组合各用新进程，计时串行执行。脚本仅为 ben 子进程设置 `DOTNET_TieredCompilation=0`，不修改系统环境。

输出包括 `summary.json`、`results.md`、逐次原始 JSON、`commands.json` 和日志。每个兼容性 JSON 包含文件 SHA-256、完整错误列表、tensor 类型分布、metadata 账本、首次/热延迟、managed 分配、RSS，以及 Inspect/Dispose 后的预算、session、compute/queue 计数。未加载模型的成功加载/推理时延保持 null。

实测结论和 NativeAOT 命令见加载验证报告（本地资料）。
