# Maomi.LLM.Runtime.Translation.M2M100

For SMALL-100, use `M2M100TranslationRuntime.Load("models/small100/model.safetensors")` with the pinned `config.json`, `sentencepiece.bpe.model` and `vocab.json`. The original F32 weights are mapped directly. M2M100-418M still requires the Maomi export.

On Windows and Linux, the convenience loader enables bounded read-ahead for the original SMALL-100 file's required SHA-256 check when multiple processors are available. On the filtered path, the loader can use spare CPU permits to prepare the tokenizer and build the vocabulary index in parallel. The model is ready only after verification and all preparation work finish.

When the first output is a forced target language or the generation limit forces EOS, the decoder still computes every layer and commits the input to its KV cache. It skips the unused vocabulary projection and argmax, saving a logical 500.44 MiB weight scan per forced step. EOS takes priority at a limit of one. Numeric tracing still computes and checks those logits. Normal execution checks finite logits only for steps that select a token from the vocabulary. See the CPU comparison（本地资料）.

Set `M2M100TranslationSessionOptions.RetainedKvBlocks` to reuse up to that many existing self-attention KV blocks per session on reset. It defaults to zero. Core clears all retained data and keeps the blocks charged to the memory budget. Each full block holds 16 tokens and costs 1.5 MiB on M2M100-418M or 384 KiB on SMALL-100 plus metadata.

Raise `EngineOptions.MaxCpuConcurrency` from its default of 1 to 4 to let large FP32 encoder and decoder projections on AVX2 use spare CPU permits. `M2M100TranslationSessionOptions.MaxProjectionThreads` defaults to 4 including the caller. Set it to 1 to disable intra-request parallelism.

This module runs the Maomi F32 safetensors exports of M2M100-418M and SMALL-100 with a native C# tokenizer, encoder and incremental greedy decoder on Maomi.LLM.Runtime.

Register `M2M100TranslationRuntime.Adapter` in the host's `ModelAdapterRegistry` and pass the export's `model.safetensors` to `ModelLoader`. Keep its versioned `config.json` alongside it. Registry dispatch uses Hugging Face model type `m2m_100`. For exported files the adapter requires the versioned Maomi export identity and checks the complete schema and auxiliary digests. Hosts can set `EngineOptions.ExpectedModelSha256` to verify the whole export on the same file handle before loading.

| Export | Encoder layers | Decoder layers | Unique F32 parameters | Encoder language prefix | First generated token |
|---|---:|---:|---:|---|---|
| `m2m100-418m` | 12 | 12 | 483,905,536 | Source language | Forced target language |
| `small100` | 12 | 3 | 332,735,488 | Target language | Selected by the model |

Both profiles share the encoder embedding, decoder embedding and output projection as `model.shared.weight`. They use the exported sinusoidal position buffer. Neural tensors stay mapped through Core. The loaded model owns the derived tokenizer and position data for the duration of its leases.

The tokenizer interprets the supplied SentencePiece BPE model and its `nmt_nfkc` character map in C#. It applies literal special-token splitting before normalizing ordinary segments and supports the 100 exact language codes from the export. SMALL-100's literal `<unk>` maps to 128111 while unmapped pieces fall back to 3. Encoder inputs end with EOS 2. The tokenizer rejects malformed Unicode and input exceeding 65,536 UTF-8 bytes, 262,144 normalized UTF-8 bytes or 512 encoder IDs including language and EOS. The declared generation limit is 160 new tokens.

## Optional decoder layout

For repeated translation on AVX2 with FMA enabled, register `PackedAdapter` to build a shared decoder copy while loading. Pass the original or exported SMALL-100 file, or the M2M100-418M export, as the first argument to this console program.

```csharp
using System;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

var loader = new ModelLoader(
    new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = 2 },
    adapters: new ModelAdapterRegistry(M2M100TranslationRuntime.PackedAdapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(args[0]);
using var session = model.CreateM2M100TranslationSession(new() { MaxProjectionThreads = 2 });

foreach (string target in new[] { "en", "ja", "fr" })
{
    var result = session.Run(new("请勿删除备份。", "zh", target));
    if (result.ReachedTokenLimit) throw new InvalidOperationException("Translation truncated");
    Console.WriteLine($"{target}  {result.Text}");
}
```

The loader reserves an additional 334.5 MiB for SMALL-100 or 586.7 MiB for M2M100-418M before building the copy. A budget shortfall raises `EngineError.BudgetExceeded`. The shared embedding and eligible decoder matrices use interleaved 16-bit codes only when every value converts back to its original F32 bits. The remaining matrices use their mapped weights. On CPUs without AVX2 or with FMA disabled the adapter uses the mapped path and skips the additional reservation. Each session owns its translation state and only the immutable weights are shared.

`M2M100TranslationRuntime.Load` selects `FilteredAdapter` on .NET 10+ with AVX2, FMA and AVX-VNNI. Its 128 MiB vocabulary index and compact decoder weights together reserve about 212 MiB for SMALL-100 or 464 MiB for M2M100-418M above the mapped layout. Other platforms use the mapped `Adapter`, which hosts can also register explicitly.

## Sharing vocabulary reads across sessions

For concurrent SMALL-100 or M2M100-418M requests, register `M2M100TranslationRuntime.BatchedAdapter` when loading the model. On AVX2 with FMA, this adapter builds the same lossless decoder layout as `PackedAdapter` and reserves another 44,928 bytes per model and 4,608 bytes per operation for vocabulary batching. If the shared vocabulary cannot be represented exactly, the model uses its mapped vocabulary. Other CPU paths use the original layout.

The following example shares four dedicated workers across eight sessions on one loaded model. Each session takes the next available request as soon as its current one completes. The output array restores input order. Ready decoder rows can share a scan of the vocabulary across language directions. The source sentence, generated IDs, stop condition and KV state belong to each request.

```csharp
using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

var loader = new ModelLoader(
    new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = 4 },
    adapters: new ModelAdapterRegistry(M2M100TranslationRuntime.BatchedAdapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(args[0]);
await using var runtime = model.CreateInferenceRuntime(new()
{
    WorkerCount = 4, UseDedicatedWorkers = true,
    MaxSessions = 8, MaxQueuedTasks = 8, MaxOperationStateBytes = 96L << 20
});
M2M100TranslationRequest[] inputs =
{
    new("The server uses TCP port 8080."), new("请勿删除备份。", "zh", "en"),
    new("Check the order number."), new("请关闭窗口。", "zh", "en"),
    new("The next train arrives in five minutes."), new("明天见。", "zh", "en"),
    new("Send the invoice by Friday."), new("您的订单已经发货。", "zh", "en"),
    new("Keep the receipt."), new("请检查文件大小。", "zh", "en")
};
var outputs = new string[inputs.Length];
int next = -1;
await Task.WhenAll(Enumerable.Range(0, 8).Select(_ => TranslateAsync()));
foreach (var text in outputs) Console.WriteLine(text);

async Task TranslateAsync()
{
    await using var session = runtime.CreateM2M100TranslationSession(
        model, new() { MaxProjectionThreads = 1 });
    while (true)
    {
        int i = Interlocked.Increment(ref next);
        if (i >= inputs.Length) return;
        var result = await session.Submit(inputs[i]).Completion;
        if (result.Status != InferenceTaskStatus.Completed ||
            result.Output is not { ReachedTokenLimit: false } output)
            throw new InvalidOperationException($"Row {i} failed or reached its limit ({result.Status})");
        outputs[i] = output.Text;
    }
}
```

For the first two inputs on .NET 11, SMALL-100 returned “服务器使用 TCP 8080 端口。” and `Please do not delete the backup.` The 418M model returned “服务器使用 TCP 端口 8080。” and the same English text.

Check meaning independently of concurrency. Both models translated `Keep the receipt.` as “保持接收。” The intended instruction is “请保留收据。”

With one projection thread per session, up to three ready rows share a decoder step when active vocabulary requests exceed the model’s CPU permits. With four permits the eight sessions above can share internal projections as well as a vocabulary scan. An operation already in a group completes its step even when another request finishes. Each row uses its own source length, target position and attention history. The owner appends its new keys and values to its own transaction. A separate queue combines up to eight rows for the final vocabulary scan. Both queues take ready rows immediately. A lone active decoder runs independently.

The single-threaded batch path reserves another 3.75 MiB for SMALL-100 or 15 MiB for 418M, plus 5,120 bytes per operation. It allocates the temporary self-attention mirror in 8-token blocks and reads back only missing steps after a forced token or a single-row step. For a manually configured runtime, use the bound program’s `OperationStateBytes` to size the allowance. The example below budgets 96 MiB, enough for the 418M batch path.

## Running an independent translation

```csharp
using Maomi.LLM.Runtime.Models.Translation.M2M100;

// model is a LoadedModel opened through the registered adapter.
await using var runtime = model.CreateInferenceRuntime(new()
{
    MaxOperationStateBytes = 96L * 1024 * 1024
});
await using var session = runtime.CreateM2M100TranslationSession(model);
var task = session.Submit(new("Hello, world!", "en", "zh"));
var result = await task.Completion;
if (result.Status == Maomi.LLM.Runtime.Inference.InferenceTaskStatus.Completed)
    Console.WriteLine(result.Output!.Text);
```

Each session admits one independent request at a time, including queued work. `ExpectedRevision` checks the current snapshot before the facade resets the sequence. Admission failure after a reset advances the revision and changes the sequence ID. Read `Snapshot` before retrying. The synchronous `model.CreateM2M100TranslationSession()` convenience facade configures its own bounded runtime. Call its `Run` and synchronous `Dispose` from outside a scheduler compute callback.

Prefer the family factory for the profile's exact cache layout. If you supply `M2M100TranslationProgram` directly to Core's `CreateSession`, set `KvCacheLayout` to token-major `Float32`, with 12 decoder layers for M2M100-418M or 3 for SMALL-100, 16 heads, head width 64 and a capacity of 160 tokens. The inference context exposes cache operations without exposing the configured layout for inspection. Start with an empty sequence and call `ResetSession()` while idle before submitting the next independent source.

Each admitted task claims 4,194,304 bytes of Core scratch capacity until it completes, including queued time and decoder yields. Core allocates backing arrays lazily, rents and clears their contents per step, and can retain completed arrays for reuse. A shared runtime can retain more arrays than workers; size the budget for admitted tasks rather than worker count alone. At maximum source length the retained cross-attention keys and values take 48 MiB for M2M100-418M and 12 MiB for SMALL-100. The operation allowance also covers 32 MiB of tokenizer and managed state, for base totals of 80 MiB and 44 MiB respectively, plus the applicable batch allowances above. For a shared runtime, set `MaxOperationStateBytes` to at least the relevant total. Core's 64 MiB default admits SMALL-100. Set the loader's controlled-memory budget to accommodate the loaded model, admitted tasks, session caches and scratch capacity.

The worker runs the encoder and all cross projections in one scheduling step. Cancellation is checked within layers and projection kernels. Other ready tasks can run after this step and after each complete decoder token. A separate publication step decodes the text. Each step returns its scratch to Core for clearing. The encoder uses the operation’s cross KV array for temporary matrices until the final normalization. It then projects through the expired hidden-state buffer and writes the persistent cross KV. The decoder uses Core scratch, and Core owns the sole persistent self KV in its token-major transactional cache. Returned text and read-only token snapshots remain usable after disposal of the task resources, session, runtime and model.

`MaxNewTokens` accepts 1 through 160 and includes EOS. A final allowed step forces EOS, including when the limit is 1. `TokenIds` includes decoder start token 2. `GeneratedTokenIds` contains each sampled token through EOS. Core commits the decoder input IDs, including the start token through the input that predicted EOS. The sampled EOS is only in the output. Streaming yields invariant decimal token ID strings, including EOS. Read the successful completed result's `Output.Text` for the translated text.

See `tools/model-research/m2m100-native/README.md` for export and independent reference provenance.
