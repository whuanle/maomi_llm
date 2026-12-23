# 决策模型 CLI

从仓库根目录构建，给每次构建独立 artifacts path：

```powershell
dotnet build src/Maomi.LLM.Cli -c Release --artifacts-path artifacts/my-unique-decision-cli
$cli='artifacts/my-unique-decision-cli/bin/Maomi.LLM.Cli/release/Maomi.LLM.Cli.dll'
dotnet $cli decision --profile verdict-small --model G:/models/maomi-bench/verdict-small/model.safetensors --input request.json --request-id route-1 --timeout-ms 30000
```

Verdict/Watt 的 request.json：

```json
{"operation":"choose","state":"I was billed twice.","instructions":"Classify the request.","options":[{"label":"billing","description":"Payments and refunds"},{"label":"technical","description":"Errors and outages"}]}
```

Score 使用 `"operation":"score","levels":["negative","neutral","positive"]`；Noul 使用 `"operation":"noul"` 与 state/instructions；Tokenize 使用 `{"operation":"tokenize","text":"Hello."}`。多题 `operation:"run"` 接受 `questions` 数组，各项含 id、operation、instructions、options/levels；仅 Verdict 可把 state 换成 JSON object/array/scalar，按固定上游协议展开。

JevOS 的 `--profile` 与权重一一对应。v4 Q8_0 用 `jevos-v4`，v5 Q8_0 用 `jevos-v5`，v4 Q4_K_M 用 `jevos-v4-q4`。原来通过 v4 包加载 Q4 的 C# 调用方请切换到 [JevOS.Q4 包](../../src/Maomi.LLM.Runtime.Jev.JevOS.Q4/README.md)和 `Maomi.LLM.Runtime.Models.Jev.JevOS.Q4` 命名空间。

三个 JevOS 入口均默认使用浮点激活。v4、v5 的 Q8_0 也支持 `--int8-activations true`，CLI 在推理期间按需打包。常驻服务可以通过 C# 的 `JevOsRuntime.LoadWithInt8Activations(path, prepackWeights: true)` 在加载时预打包，每份模型额外保存 472.5 MiB。Q8 使用 [0.44, 0.56] 的重算区间，Q4 使用 [0.475, 0.525]。参见 [Q8 速度与内存复测](../../benchmarks/Maomi.LLM.Decision.Latency/COMMUNITY-100-Q8-INT8.md)。

下面的命令显式选择 INT8 激活，要求 .NET 10 及以上版本、AVX2、FMA 和 AVX-VNNI。输出概率可能变化，临界结果会按原精度重算。详见[性能与精度实测](../../benchmarks/Maomi.LLM.Decision.Latency/COMMUNITY-100-Q4-INT8.md)。

```powershell
@{ operation = 'run'; state = 'The train is late.'; instructions = 'Is the train on time?' } | ConvertTo-Json | Set-Content -Encoding utf8NoBOM jevos-input.json
dotnet $cli decision --profile jevos-v4-q4 --model G:/models/maomi-bench/jevos-v4/jevos-v4-q4_k_m.gguf --input jevos-input.json --int8-activations true
```

本例在 JevOS v4 Q4_K_M 上返回 `output.binary.answer = false`，`yesProbability` 约为 0.01496，输入共 23 个 token。

Choose 用字符串数组 candidates，Score 用字符串数组 levels；Noul/run 使用 state/instructions 执行原二元 Run。另支持 `run-prompt` 的 prompt、`run-tokens` 的 tokens、tokenize 的 text。不同架构的候选协议不相同，不隐式把对象候选改成 JevOS 文本。未知操作（包括 chat/embedding）明确拒绝。

`--sha256 <64hex>` 在映射前实际校验完整文件；值必须来自宿主信任的发布清单。`--cancel-after-ms <ms>` 在 session 创建后请求取消，`--timeout-ms <ms>` 是 Core 任务 deadline。Ctrl+C 可取消加载或任务。JSON 文件最多 256 KiB/depth32，系列继续执行自己的字节/token/候选门槛；Watt 的整个 packed 请求最多 8192。运行结果为一行 JSON，含任务、会话、模型身份和 RequestId；业务关联不是权限或自动去重凭证。

退出码：成功 0、任务失败 1、无效参数/不支持组合 2、取消 5、任务超时 6；加载 EngineException 沿用既有 CLI 错误映射。清理与 drain 在进程返回前完成。Windows x64 NativeAOT 命令增加 `-r win-x64 -p:PublishAot=true -p:OS=Windows_NT -p:IlcInstructionSet=avx2`，并使用新的 artifacts path/output。

本轮实际执行与限制见 集中报告（本地资料）。
