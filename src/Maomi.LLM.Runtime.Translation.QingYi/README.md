# Maomi.LLM.Runtime.Translation.QingYi

一份 143.85 MB 的 INT8 模型支持英文与简体中文互译。分词、编码和解码都由 C# 在 CPU 上执行，无需 Python、CTranslate2 动态库或模型转换。

## 下载和加载

安装同版本的 `Maomi.LLM.Models` 和 `Maomi.LLM.Runtime.Translation.QingYi`。从 `0.1.0` 起支持此模型，当前稳定版为 `0.1.2`。

```csharp
using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

using var downloader = new ModelDownloader();
var files = await downloader.DownloadAsync("qingyi-mt-140m");
using var translator = QingYiTranslationRuntime.Load(files.EntryPath);
Console.WriteLine(translator.Translate("The server uses TCP port 8080.", "en", "zh"));
Console.WriteLine(translator.Translate("您的退款将在三个工作日内到账。", "zh", "en"));
```

离线使用时将 [QingYi-MT-140M 固定版本](https://huggingface.co/maximeIci/QingYi-MT-140M/tree/771fd312d54e50d406773ac18e44c28de602ebff) 的 `model.bin`、`spm.model`、`config.json` 和 `shared_vocabulary.json` 放在同一目录。将目录或其中的 `model.bin` 路径传给 `Load`。加载器校验四个文件的长度和 SHA-256，仅适配该版本。

## 性能和限制

- 源语言与目标语言使用 `en` 和 `zh`，简体中文也接受 `zh-hans`。方向标签由分词器自动插入。
- 每次处理一句，输入最多 512 个词元，包含方向标签和结束符。输出最多生成 160 步。输入太长时请先分句。达到上限仍未结束时，`Translate` 抛出 `EngineException`，`Run` 可读取部分译文和 `ReachedTokenLimit`。
- 默认保留两个候选，重复惩罚 1.05，禁止重复四元组。追求更低延迟可调用 `translator.Run(text, "en", "zh", new() { BeamSize = 1 })`。切换后请用业务样例检查金额、否定词和变量。
- 重复使用同一个翻译器可复用权重和工作区。并发调用在单个实例上串行执行。使用 `LoadWithBudget` 时，每个实例预留 208 MiB 和一个会话名额。此数值用于预算记账，实际进程工作集随环境变化。
- 支持小端 CPU。INT8 矩阵乘法优先使用 AVX2，在 .NET 10 及以上可使用 AVX-VNNI，缺少 AVX2 时使用标量计算。

在仓库根目录执行 `dotnet run --project tests/Maomi.LLM.QingYi.Tests -c Release -- models/qingyi-mt-140m` 可验证分词、双向翻译、长度限制和资源释放。
