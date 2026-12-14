# Maomi LLM

Maomi LLM 是面向 CPU 的纯 C# 模型运行时。核心管理加载、内存预算与调度，各模型包实现推理逻辑、数据布局和 SIMD 内核。使用 GGUF 或 Safetensors 时，请核对模型架构、权重类型与对应包的支持范围。

- [文档目录](docs/README.md) · [模型下载和加载](docs/models/download-and-load.md) · [支持矩阵](docs/models/support-matrix.md)
- [模型包开发指南](docs/model-package-architecture.md) · [模块扩展](docs/runtime-modules.md) · [任务和缓存](docs/runtime-sessions-tasks-kv.md)
- [OCR 架构](docs/runtime-ocr-cpu-architecture.md) · [BM25 检索](docs/retrieval/bm25.md) · [ONNX 示例](src/Maomi.Runtime.Onnx/README.md)

## .NET 版本

Maomi.Runtime 和各模型 NuGet 包同时提供 `net8.0`、`net9.0`、`net10.0` 和 `net11.0` 程序集。应用按自身的目标框架引用同一版本的包，NuGet 自动选择对应程序集。

从源码构建使用 [.NET 11 SDK](global.json)（11.0.100 功能带，允许补丁更新）。CLI、OCR Demo 和核心测试默认运行在 .NET 10，保留原有脚本的输出路径。可以用 `MaomiAppFramework` 选择其他版本，运行时需要安装对应的 .NET Runtime。

```powershell
dotnet run --project src/Maomi.Cli -c Release -p:MaomiAppFramework=net11.0 -- inspect tests/fixtures/jev/maomi-jev-reference.gguf --json
dotnet run --project tests/Maomi.Runtime.Tests -c Release -p:MaomiAppFramework=net8.0 -- --suite all --fixtures tests/fixtures
```

在安装四个运行时的机器上，执行 `pwsh -File tools/test-target-frameworks.ps1` 可打包全部模块、检查独立消费项目实际引用的 DLL、运行 JEV 示例和各版本的 Core、Runtime 与 CLI 测试。脚本只使用本地包源中的 Maomi 包，不发布到 NuGet。

.NET 8 的部分分词查找会创建临时字符串，向量指数运算逐元素计算。自定义模型在 .NET 8 上使用泛型回调时只能传普通状态，内置模型通过专用同步回调传递栈上状态。各版本的吞吐量和分配量应分别测量。

## 构建与示例

解决方案中的部分测试和基准项目会直接引用 NuGet 包。在没有这些包的环境中，先在仓库根目录生成同版本依赖，再构建。每次重打包请指定新版本和新目录。

```powershell
$version = '0.2.0-alpha.local.' + (Get-Date -Format yyyyMMddHHmmss)
$feed = "artifacts/local-$version"
./tools/pack-runtime-modules.ps1 -Version $version -OutputPath $feed
dotnet build Maomi.slnx -c Release "-p:MaomiPackageVersion=$version" "-p:RestoreAdditionalProjectSources=$((Resolve-Path $feed).Path)"
dotnet run --project src/Maomi.Cli -c Release -- inspect tests/fixtures/jev/maomi-jev-reference.gguf --json
dotnet run --project src/Maomi.Cli -c Release -- run-jev tests/fixtures/jev/maomi-jev-reference.gguf --events tests/fixtures/jev/events.jsonl
dotnet run --project tests/Maomi.Runtime.Tests -c Release -- --suite all --fixtures tests/fixtures
pwsh -NoProfile -File tests/Maomi.Cli.Tests.ps1 -CliPath src/Maomi.Cli/bin/Release/net10.0/Maomi.Cli.dll
```

`inspect` 可省略 `--json`。它读取有界目录、元数据与必需小常量，不 hash 或读取整个权重；JSON 给出独立 Format/Architecture/Compute 状态、具体 issues、张量形状/类型/bytes 与策略估算。未证实的信息为 null/NotEvaluated。

模型输入必须可读且可seek；Windows NUL等字符设备以IoError/退出1拒绝，不用于模型映射。events流只要求可读，仍支持不可seek的命名管道。

`run-jev` 为一个文件创建一个初始全零的会话，按事件顺序提交，每条输出 `line`、数字数组 `logits[4]`、`scores[4]`、`nextState[32]`。事件格式：

```json
{"features":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"name":"example.txt"}
```

恰好两个字段，不接受重复或未知字段。features 恰为16个 [-128,127] JSON 整数；name 为有效 Unicode string。文件必须严格 UTF-8、无 BOM。LF 分行，可用 CRLF；仅 LF 前的一个 CR 不计入16KiB行上限，最后未换行记录可接受。空行是错误，空文件接受为零事件。最多10000个物理记录，每条 UTF-8 payload 最多16384B；固定缓冲在写入超限字节前拒绝，不先读取整个文件或整行再限长。成功事件独立提交，后续坏行或取消不回滚已输出事件。读取支持只读非 seek 流和取消。

退出码：0=完整可执行检查/成功运行；1=损坏、schema/事件格式或IO错误；2=命令参数；3=不支持或仅部分可识别；4=资源或输入上限；5=取消。多 issue 时损坏/IO优先于资源上限，再优先于不支持。Ctrl+C/Break 安装取消 handler；本机实际 Ctrl+Break 阻塞读取测试见验收记录。

SDK 使用（引用 `Maomi.Runtime` 与 `Maomi.Runtime.Jev` 项目/包；[模块依赖与扩展契约](docs/runtime-modules.md)）：

```csharp
using Maomi.Runtime;
using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Models.Jev;

var adapters = new ModelAdapterRegistry(JevRuntime.Adapter);
ModelLoader loader = new(adapters: adapters);
using LoadedModel loaded = loader.Load("maomi-jev-reference.gguf");
using JevSession session = loaded.CreateJevSession();
sbyte[] features = new sbyte[16]; // host 填入当前事件的结构化特征
JevResult result = session.Run(features, "example.txt");
// 每个事件流持有自己的 session；下一次 Run 自行沿用状态。
```

Windows x64 NativeAOT 发布：已有 VS C++/Windows SDK 工具链时运行 `pwsh -NoProfile -File tools/publish-win-x64.ps1`。脚本顺序 build/publish/验证、保留并计量默认 PDB和原始上游许可通知、创建 ZIP/解压验证和 SHA-256 清单，不安装工具链。NativeAOT 无需单独安装 .NET；JIT DLL 需要 .NET 10。系统 DLL/UCRT、模型、OS和开发工具不计入 CLI 基础包但仍需分别规划。
