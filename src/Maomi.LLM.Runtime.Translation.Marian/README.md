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

Encoder and source-bound cross projections execute in one cooperative fragment; one decoder input token executes per subsequent fragment and yields. Final output publication is separate. Encoder kernels check cancellation, but the encoder cannot be preempted for fairness mid-fragment. Cross KV is bounded operation state; encoder output and layer temporaries are scratch; persistent self KV is exclusively Core token-major storage.

## CPU and memory

The program declares 2 MiB of worker scratch. Its 28 MiB operation allowance includes up to 12 MiB of source-dependent K/V. Before those projections are written, the encoder borrows that same operation buffer for temporary activations. Each source K/V matrix is stored in head order once and reused until disposal. No cross-request cache is kept.

On AVX2, F16 encoder projections expand four output columns at a time in at most 32 KiB of stack space. Decoder projections unpack directly into eight F32 accumulation lanes. Both honor the loaded model's FMA setting and reject nonfinite weights. Other CPUs use the existing dispatch path. See measurements and scope（本地资料）.

## Synchronous compatibility

```csharp
using var session = model.CreateMarianTranslationSession(new() { MaxNewTokens = 160 });
Console.WriteLine(session.Run("The server uses TCP port 8080.").Text);
```

This facade owns one bounded runtime and one Core session and submits the same production program. It no longer inherits `ModelSession`; there is no old lease/arena or nested worker submission. Call it outside CPU callbacks. Synchronous Dispose drains active work; DisposeAsync uses Core cancellation and drain semantics.

Bounds remain 65,536 source UTF8 bytes, 262,144 normalized bytes and 512 source tokens including wrapper/EOS. Invalid Unicode is rejected. `MaxNewTokens` is 1–160 including final EOS. `TokenIds` includes decoder start, `GeneratedTokenIds` excludes it; both are immutable defensive snapshots. `ForcedEos` aliases `ReachedTokenLimit`. Cache length counts Forward inputs, so final sampled EOS has no KV.

Streaming is opt-in through submission options. Each data event's Delta is the decimal sampled token ID (including EOS), not incremental translated text; Completed output supplies the final text. Consume Events concurrently with Completion. Core terminates slow consumers and rolls back. A data event is provisional until the terminal success event.

Migration, resource accounting, actual commands and qualification（本地资料）. Original quality gates and known Hello/email model defects（本地资料） are retained.
