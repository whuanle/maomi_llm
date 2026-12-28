# 从源码构建 Maomi LLM

以下命令均在仓库根目录执行。

## .NET 版本

Maomi.LLM.Runtime 和各模型 NuGet 包同时提供 `net8.0`、`net9.0`、`net10.0` 和 `net11.0` 程序集。应用按自身的目标框架引用同一版本的包，NuGet 自动选择对应程序集。

从源码构建使用 [.NET 11 SDK](../global.json)（11.0.100 功能带，允许补丁更新）。Web 服务端、Blazor 客户端和所有 Native AOT 应用统一使用 `net11.0`。发布时传入 `-p:PublishAot=true` 即可。所有测试项目、Demo、性能基准、CLI 和工具默认使用 .NET 11。需要验证旧版本兼容性时，可在普通 JIT 构建中显式指定 `MaomiAppFramework`。

```powershell
dotnet run --project src/Maomi.LLM.Cli -c Release -- inspect tests/fixtures/jev/maomi-jev-reference.gguf --json
dotnet run --project tests/Maomi.LLM.Runtime.Tests -c Release -p:MaomiAppFramework=net8.0 -- --suite all --fixtures tests/fixtures
```

在安装四个运行时的机器上，执行 `pwsh -File tools/test-target-frameworks.ps1` 可打包全部模块、检查独立消费项目实际引用的 DLL、先验证 .NET 11 的 JEV 示例、Core、Runtime 与 CLI 测试，再依次验证 .NET 10、9、8。脚本只使用本地包源中的 Maomi 包，不发布到 NuGet。

.NET 8 的部分分词查找会创建临时字符串，向量指数运算逐元素计算。自定义模型在 .NET 8 上使用泛型回调时只能传普通状态，内置模型通过专用同步回调传递栈上状态。各版本的吞吐量和分配量应分别测量。

## 构建与测试

解决方案中的部分测试和基准项目会直接引用 NuGet 包。在没有这些包的环境中，先在仓库根目录生成同版本依赖，再构建。每次重打包请指定新版本和新目录。

```powershell
$baseVersion = ([xml](Get-Content Directory.Build.props -Raw)).Project.PropertyGroup.MaomiPackageVersion.InnerText.Split('-')[0]
$version = "$baseVersion-alpha.local." + (Get-Date -Format yyyyMMddHHmmss)
$feed = "artifacts/local-$version"
./tools/pack-runtime-modules.ps1 -Version $version -OutputPath $feed
dotnet build Maomi.LLM.slnx -c Release "-p:MaomiPackageVersion=$version" "-p:RestoreAdditionalProjectSources=$((Resolve-Path $feed).Path)"
dotnet run --project src/Maomi.LLM.Cli -c Release -- inspect tests/fixtures/jev/maomi-jev-reference.gguf --json
dotnet run --project src/Maomi.LLM.Cli -c Release -- run-jev tests/fixtures/jev/maomi-jev-reference.gguf --events tests/fixtures/jev/events.jsonl
dotnet run --project tests/Maomi.LLM.Runtime.Tests -c Release -- --suite all --fixtures tests/fixtures
pwsh -NoProfile -File tests/Maomi.LLM.Cli.Tests.ps1 -CliPath src/Maomi.LLM.Cli/bin/Release/net11.0/Maomi.LLM.Cli.dll
```

有关 CLI 输出、事件格式和退出码，请参阅 [JEV 参考模型](models/jev-reference.md)。

## Windows x64 NativeAOT

已有 VS C++/Windows SDK 工具链时运行 `pwsh -NoProfile -File tools/publish-win-x64.ps1`。脚本顺序 build/publish/验证、保留并计量默认 PDB和原始上游许可通知、创建 ZIP/解压验证和 SHA-256 清单，不安装工具链。NativeAOT 无需单独安装 .NET；默认 JIT DLL 需要 .NET 11。系统 DLL/UCRT、模型、OS和开发工具不计入 CLI 基础包但仍需分别规划。

## 项目与包命名

解决方案为 `Maomi.LLM.slnx`，项目、程序集、NuGet 包和 C# 命名空间统一使用 `Maomi.LLM.` 前缀。核心包为 `Maomi.LLM.Runtime`，例如 OCR v6 使用 `Maomi.LLM.Runtime.Ocr.PpOcrV6`。Embedding 只发布 5 个实现包：`Embedding`、`Embedding.Bert`、`Embedding.Encoders`、`Embedding.MiniLM` 和 `Embedding.JevEmbed`；原 BGE/E5/GTE/Encoder 家族类型仍保留在现有命名空间中。命令行入口为 `Maomi.LLM.Cli`。

升级已有应用时，在本仓库提供的包名和命名空间中将 `LLM.` 插入 `Maomi.` 之后。同步更新项目引用、反射使用的类型名、DLL 路径和部署脚本，重新还原并编译。模型 profile、权重文件和词表无需更名或重新导出。
