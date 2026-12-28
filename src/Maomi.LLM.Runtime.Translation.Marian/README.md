# Maomi.LLM.Runtime.Translation.Marian

Set `MarianTranslationSessionOptions.RetainedKvBlocks` to reuse up to that many existing self-attention KV blocks per session on reset. It defaults to zero. Core clears all retained data and keeps the blocks charged to the memory budget. Each full block holds 16 tokens and costs 384 KiB plus metadata.

Pure C# CPU implementation of the frozen OPUS English → Simplified Chinese `maomi-marian` v1 profile. F32/F16/Q8_0 weights share F32 activations and KV. Arbitrary Marian, NLLB, HY-MT2 and raw checkpoints are unsupported. The package depends only on Core; no umbrella Translation package is required.

## Production task API

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Marian;

var loader = new ModelLoader(new() { MaxControlledBytes = 512L * 1024 * 1024 },
    adapters: new ModelAdapterRegistry(MarianTranslationRuntime.Adapter));
using var model = loader.Load("maomi-marian-en-zh-f16.gguf");
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2 });
await using var session = runtime.CreateMarianTranslationSession(model);
var task = session.Submit("The server uses TCP port 8080.", new()
{
    ExpectedRevision = session.Snapshot.Revision,
    Timeout = TimeSpan.FromSeconds(30)
});
var result = await task.Completion;
if (result.Status == InferenceTaskStatus.Completed) Console.WriteLine(result.Output!.Text);
```

Each submission is an independent translation. The facade checks Busy and the caller's current revision, then resets the idle sequence and submits with its new revision. Busy/stale submissions do not reset the cache. Reset followed by an admission failure still changes the sequence/revision; read Snapshot again before retry. A successful request advances revision twice (reset + commit). Core owns the only session lease, CPU admission, scratch and transactional self KV. `MarianTranslationProgram` also supports direct Core sessions with an explicitly matching F32 layout and idle Reset before each source.

Encoder and source-bound cross projections execute in one cooperative fragment; each later fragment advances at most one decoder token. A batched token may span several fragments. Final output publication is separate. Encoder kernels check cancellation, but the encoder cannot be preempted for fairness mid-fragment. Cross KV is bounded operation state; encoder output and layer temporaries are scratch; persistent self KV is exclusively Core token-major storage.

## CPU and memory

The program declares 1 MiB of worker scratch. Its base 28 MiB operation allowance includes up to 12 MiB of source-dependent K/V. Before those projections are written, the encoder borrows that same operation buffer for temporary activations. Each source K/V matrix is stored in head order once and reused until disposal. No cross-request cache is kept.

F32 projections with AVX2 and FMA reuse the same weights across three rows of four output columns, or compute eight output columns together for a single row. Each parallel partition respects the original row stride. The accumulation order matches the mapped F32 kernel.

On AVX2, raise `EngineOptions.MaxCpuConcurrency` above its default of 1 to let a translation borrow spare CPU permits for large F32 projections and single-row F16/Q8_0 projections. The default `MarianTranslationSessionOptions.MaxProjectionThreads` is 4 including the caller. Set it to 1 when assigning one CPU per session.

Pass the F16 GGUF path as the first argument to this console program. The loader builds a shared interleaved decoder copy on AVX2 with FMA enabled.

```csharp
using System;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Marian;

var loader = new ModelLoader(
    new() { MaxControlledBytes = 512L << 20, MaxCpuConcurrency = 2 },
    adapters: new ModelAdapterRegistry(MarianTranslationRuntime.PackedAdapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(args[0]);
using var session = model.CreateMarianTranslationSession(new() { MaxProjectionThreads = 2 });
var result = session.Run("The server uses TCP port 8080.");
if (result.ReachedTokenLimit) throw new InvalidOperationException("Translation truncated");
Console.WriteLine(result.Text);
```

The pinned F16 file requires an extra 110,804,154 controlled bytes (105.7 MiB) per loaded model. The loader reserves this allowance before building the copy. Insufficient capacity raises `EngineError.BudgetExceeded`. The copy stores only immutable weights and is released with the model. Each matrix must round-trip exactly to the original F32 activation-kernel input values. Other matrices use the mapped path. The ordinary `Adapter` and `Load` use mapped F16 weights.

`MarianTranslationRuntime.Load` builds a 33 MiB vocabulary index for F32 on .NET 10+ with AVX2, FMA and AVX-VNNI. It uses mapped projections for F16, Q8_0 and other hardware. Register `Adapter` explicitly to use mapped projections for every precision.

On AVX2, F16 encoder projections expand four output columns at a time in at most 32 KiB of stack space. Decoder projections unpack directly into eight F32 accumulation lanes. Both honor the loaded model's FMA setting and reject nonfinite weights. Other CPUs use the existing dispatch path. See measurements and scope（本地资料）.

## Concurrent F32 requests

Pass the F32 GGUF path as the first argument. Both sessions share a model, a worker pool and two CPU permits. Each session accepts one translation at a time. The two tasks can finish in either order. `Task.WhenAll` returns them in submission order.

```csharp
using System;
using System.Threading.Tasks;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Marian;

var loader = new ModelLoader(
    new() { MaxControlledBytes = 1L << 30, MaxCpuConcurrency = 2 },
    adapters: new ModelAdapterRegistry(MarianTranslationRuntime.BatchedAdapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(args[0]);
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2 });
var options = new MarianTranslationSessionOptions { MaxProjectionThreads = 1 };
await using var first = runtime.CreateMarianTranslationSession(model, options);
await using var second = runtime.CreateMarianTranslationSession(model, options);
var results = await Task.WhenAll(
    first.Submit("The server uses TCP port 8080.").Completion,
    second.Submit("Please do not delete the backup.").Completion);
foreach (var result in results)
{
    if (result.Status != InferenceTaskStatus.Completed || result.Output is not { ReachedTokenLimit: false } output)
        throw new InvalidOperationException($"Translation failed or truncated ({result.Status})");
    Console.WriteLine(output.Text);
}
```

`BatchedAdapter` groups up to eight ready decoder rows for the final vocabulary projection on AVX2. It uses the selected FMA policy. A single active decoder and a full waiting queue both take the ordinary single-row path. There is no timer to fill a batch. F16, Q8_0 and scalar kernels use the mapped implementation.

The F32 AVX2 model reserves an additional 24,576 bytes at load time. Participants reduce their own 1,024-column tiles, then merge winners in vocabulary order. Each active translation needs 2,560 extra bytes of operation state for the vocabulary.

With one effective projection thread per session, the adapter also reserves 3.75 MiB plus 3,072 bytes per request. Set an explicit `MaxOperationStateBytes` to at least 31.75 MiB plus 5,632 bytes, or use the bound program’s `OperationStateBytes`. The additional K/V mirror grows in blocks of 8 tokens. An operation can join a group of up to three rows for all six decoder layers when active vocabulary requests exceed the model’s CPU permits. With two permits, the two sessions above can share the vocabulary scan. Add a third concurrent session to exercise decoder batching. Each request keeps its own KV, cancellation and output stream. When a participant stops during a projection, the remaining rows can retry separately.

To run eight sessions under a four-core budget, set the loader’s `MaxCpuConcurrency` to 4 and each session’s `MaxProjectionThreads` to 1. Create all eight sessions through the same runtime. Keep each session until its current submission finishes, then refill that slot with the next sentence.

```csharp
await using var runtime = model.CreateInferenceRuntime(new()
{
    WorkerCount = 4, UseDedicatedWorkers = true,
    MaxSessions = 8, MaxQueuedTasks = 8, MaxOperationStateBytes = 96L << 20
});
```

## Synchronous compatibility

```csharp
using var session = model.CreateMarianTranslationSession(new() { MaxNewTokens = 160 });
Console.WriteLine(session.Run("The server uses TCP port 8080.").Text);
```

This facade owns one bounded runtime and one Core session and submits the same production program. It no longer inherits `ModelSession`; there is no old lease/arena or nested worker submission. Call it outside CPU callbacks. Synchronous Dispose drains active work; DisposeAsync uses Core cancellation and drain semantics.

Bounds remain 65,536 source UTF8 bytes, 262,144 normalized bytes and 512 source tokens including wrapper/EOS. Invalid Unicode is rejected. `MaxNewTokens` is 1–160 including final EOS. `TokenIds` includes decoder start, `GeneratedTokenIds` excludes it; both are immutable defensive snapshots. `ForcedEos` aliases `ReachedTokenLimit`. Cache length counts Forward inputs, so final sampled EOS has no KV.

Streaming is opt-in through submission options. Each data event's Delta is the decimal sampled token ID (including EOS), not incremental translated text; Completed output supplies the final text. Consume Events concurrently with Completion. Core terminates slow consumers and rolls back. A data event is provisional until the terminal success event.

Migration, resource accounting, actual commands and qualification（本地资料）. Original quality gates and known Hello/email model defects（本地资料） are retained.
