# Maomi.LLM.Runtime.Translation.QingYi

一份 143.85 MB 的 INT8 模型支持英文与简体中文互译。分词、编码和解码都由 C# 在 CPU 上执行，无需 Python、CTranslate2 动态库或模型转换。

## 下载和加载

安装同版本的 `Maomi.LLM.Models` 和 `Maomi.LLM.Runtime.Translation.QingYi`。从 `0.1.0` 起支持此模型。下文的 `CountInputTokens`、`RunBatch` 和并发工作区需要使用本次源码构建的包。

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
- 每句输入最多 512 个词元，包含方向标签和结束符。输出最多生成 160 步。输入太长时请先分句。达到上限仍未结束时，`Translate` 抛出 `EngineException`，`Run` 可读取部分译文和 `ReachedTokenLimit`。
- 默认保留两个候选，重复惩罚 1.05，禁止重复四元组。追求更低延迟可调用 `translator.Run(text, "en", "zh", new() { BeamSize = 1 })`。切换后请用业务样例检查金额、否定词和变量。
- `Load` 在一个实例中共享权重和分词表，最多同时使用四个工作区。首个工作区随模型共预留 208 MiB，每新增一个预留 28 MiB 和一个会话名额，四个单句工作区合计 292 MiB。工作区在实例内复用，释放翻译器时归还预算。自定义 `LoadWithBudget` 的会话、字节或 CPU 上限较小时，超出的请求等候空闲工作区，可通过取消令牌退出。实际 RSS 见基准报告。
- 同方向多句可以调用 `RunBatch`。每个工作区最多同时解码两句，句子结束后马上从输入列表补入下一句，整批结束后按输入顺序返回。每个工作区按需为第二句多预留 28 MiB 和一个会话，默认最多 404 MiB、8 个会话。预算不足时该工作区逐句完成。传入非法输入会使这次调用失败。不同方向、候选数或输出上限应分别提交。
- 长文可用 `translator.CountInputTokens(text, "en", "zh")` 计算包含方向和 EOS 的长度。超过 512 时捕获 `EngineException` 的 `InputLimitExceeded`，按句界继续切分。生成达到上限的片段需缩短后重译。示例见 [Documents](../../benchmarks/Translation.Cpu/Documents/)。
- 支持小端 CPU。在 .NET 10 及以上且有 AVX-VNNI 时，加载器校验文件后在私有内存内按 16 个输出重排，投影可借用空闲 CPU。其余环境沿用 AVX2 或标量计算。

下面按输入顺序检查每句结果。短句可先用两句一组测量，长文可让同一工作区连续补入多句。

```csharp
string[] sentences = ["Save draft", "Sign out on all devices?"];
var results = translator.RunBatch(sentences, "en", "zh");
for (int i = 0; i < results.Count; i++)
{
    var item = results[i];
    Console.WriteLine(item.ReachedTokenLimit ? $"Split sentence {i}" : item.Text);
}
```

在仓库根目录执行 `dotnet run --project tests/Maomi.LLM.QingYi.Tests -c Release -- models/qingyi-mt-140m` 可验证分词、双向翻译、长度限制和资源释放。
