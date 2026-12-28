# Maomi LLM

[简体中文](README.md) · English

Maomi LLM is a local AI inference framework written in C#. Run OCR, translate text, generate embeddings, or detect objects in images and videos with YOLO, all on the CPU in your .NET app.

[Documentation](https://docs.whuanle.cn/en/maomi_runtime) · [Quick start](https://docs.whuanle.cn/en/maomi_runtime/01-start) · [NuGet](https://www.nuget.org/packages?q=Maomi.LLM.Runtime)

## Compare two sentences

In a .NET 8 or later console project, install the model downloader and the BGE package.

```sh
dotnet add package Maomi.LLM.Models
dotnet add package Maomi.LLM.Runtime.Embedding.Bert
```

Replace the contents of `Program.cs` with the following code and run `dotnet run`. The first run downloads the model from ModelScope to `models/`. Subsequent runs work offline.

```csharp
using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Embedding.Bge;

using var downloader = new ModelDownloader(ModelDownloadSource.ModelScope);
var files = await downloader.DownloadAsync("bge-small-en-v1.5");
using var model = BgeEmbeddingRuntime.Load(files.EntryPath);

var score = model.Similarity("How much did I spend last month?", "What were my expenses last month?");
Console.WriteLine($"{score:F4}"); // About 0.9214. Scores closer to 1 indicate more similar meanings.
```

To share models across applications, deploy [Maomi LLM Web](src/Maomi.LLM.Web/README.md) and call its HTTP API. See the [developer guides](docs/README.md) for build instructions and internals (in Chinese).
