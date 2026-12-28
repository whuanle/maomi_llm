# Maomi LLM

简体中文 · [English](README.en.md)

Maomi LLM 是用 C# 编写的本地 AI 推理框架。你可以在 .NET 应用中直接用 CPU 识别文字、翻译文本、计算文本向量，或用 YOLO 检测图像和视频中的目标。

[中文文档](https://docs.whuanle.cn/zh/maomi_runtime) · [快速入门](https://docs.whuanle.cn/zh/maomi_runtime/01-start) · [NuGet](https://www.nuget.org/packages?q=Maomi.LLM.Runtime)

## 计算两句话的相似度

在 .NET 8 或更高版本的控制台项目中安装模型下载器和 BGE 模型包。

```sh
dotnet add package Maomi.LLM.Models
dotnet add package Maomi.LLM.Runtime.Embedding.Bert
```

将以下代码写入 `Program.cs`，运行 `dotnet run`。首次运行会从 ModelScope 下载模型到 `models/`，之后可离线复用。

```csharp
using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Embedding.Bge;

using var downloader = new ModelDownloader(ModelDownloadSource.ModelScope);
var files = await downloader.DownloadAsync("bge-small-zh-v1.5");
using var model = BgeEmbeddingRuntime.Load(files.EntryPath);

var score = model.Similarity("上个月花了多少钱", "上月的消费金额是多少");
Console.WriteLine($"{score:F4}"); // 约 0.7960，越接近 1 表示语义越相似
```

多个应用需要共用模型时，可以部署 [Maomi LLM Web](src/Maomi.LLM.Web/README.md)，通过 HTTP API 调用。参与开发请参阅[仓库文档](docs/README.md)。
