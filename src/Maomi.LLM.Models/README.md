# Maomi.LLM.Models

按模型 ID 下载固定版本的权重和配套文件。下载器独立于推理包，支持 HTTP 和 SOCKS5 代理。

```csharp
using Maomi.LLM.Models;

using var downloader = new ModelDownloader();
var model = await downloader.DownloadAsync("bge-small-zh-v1.5", "models");
Console.WriteLine(model.EntryPath);
```

使用本地代理时改用 `new ModelDownloader(proxy: "http://127.0.0.1:7890")`，端口以本机配置为准。
通过 `ModelCatalog.All` 和 `ModelCatalog.Get(id).Files` 查询仓库、版本、文件地址和大小。
`ModelKind.Ready` 可直接交给对应模型包，`Source` 需要转换，`Reference` 仅供对照。
重复执行会校验已有文件并续传未完成的下载。已存在但校验失败的正式文件会保留，请另选目录或移走冲突文件。
