# Maomi.LLM.Runtime.Jev.JevOS

## INT8 activations and optional weight prepacking

Use the original Q8_0 GGUF on .NET 10 or later with AVX2, FMA and AVX-VNNI. The model validates the CPU policy before packing. `Load` uses floating-point activations. The following entry point selects approximate INT8 activations.

```csharp
using Maomi.LLM.Runtime.Models.Jev.JevOS;

using var model = JevOsRuntime.LoadWithInt8Activations(
    @"models\jevos-v4\jevos-v4-q8_0.gguf", prepackWeights: true);
var result = model.Run("The train is late.", "Is the train on time?");
```

Omit `prepackWeights` to pack each panel on demand. In long-lived services, setting it to `true` builds 472.5 MiB of immutable panels once per loaded model. The loader reserves these bytes plus 16 KiB of overhead before building the panels. All sessions on that model share the same panels. When using `ModelLoader`, select one adapter at load time (`Int8Adapter` or `PackedInt8Adapter`) and use the usual session factory. The CLI uses on-demand packing with `--profile jevos-v4 --int8-activations true`.

Both INT8 modes use the same arithmetic. They keep floating-point activations for K/V, the final block and classification. When the initial Yes probability falls in [0.44, 0.56], the affected prompt runs again with floating-point activations. This empirical guard can increase latency near the boundary. Other inputs may still change probability or decision.

## Independent binary decisions

```csharp
using var session = model.CreateJevOsSession();
var answers = session.RunBatch([
    ("The train is late.", "Is the train on time?"),
    ("The library is closed.", "Is the library open?")
]);
```

The equivalent task API accepts `JevOsRequest.RunBatch(...)` and returns
`JevOsOutput.Batch`. Supply two or three independent pairs. Each prompt is
limited to 512 tokens. Complete prompts are grouped in submission order up to
512 total tokens per forward. Each group shares quantized projection panels, with
separate RoPE positions and attention boundaries. A larger total is split
between prompts. All answers commit together. No prompt data is retained
across calls. Choose and Score retain their existing prefix reuse policy.

The CLI accepts the following decision input with the `jevos-v4` profile.
The answer list is in `output.batch`. Single decisions keep their original JSON shape.

```json
{
  "operation": "run-batch",
  "items": [
    { "state": "The train is late.", "instructions": "Is it late?" },
    { "state": "The library is closed.", "instructions": "Is it open?" }
  ]
}
```

## CPU execution

The AVX2/FMA projection computes three token rows and four columns at once. For 12 or more rows, it processes up to 72 rows per block for the 4608-wide down projection and 180 rows for narrower matrices. FFN workers fold 16 up columns into their own gate slice. For 64 or more query rows, four query heads share each K/V load and process blocks of up to 32 rows in descending order of causal length. Each row retains its own causal limit and FP64 accumulation order.

`JevOsRuntime.Load` and `CreateEngineOptions()` default to `Math.Min(4, Environment.ProcessorCount)` CPU permits per scheduler. Use `JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = 1 }` with a model loader for serial execution. The session factories borrow spare permits for large projections. A standalone `JevOsInferenceProgram(kernels)` stays serial. On Windows 11 hybrid CPUs the model temporarily prefers performance cores during synchronous compute when the process has unrestricted affinity and the host has no selected CPU sets.

Independent pure C# CPU module for the frozen **JevOS v4 Q8_0 binary decision** profile. Depends only on `Maomi.LLM.Runtime`; register `JevOsRuntime.Adapter` explicitly. The existing event-model `Maomi.LLM.Runtime.Jev` is a separate package.

This package owns its schema, tokenizer, forward computation and result conversion. Its production `JevOsInferenceProgram` uses Core-owned task identities, exclusive sessions, CPU admission, scratch, deadlines, cancellation and cleanup. It does not accept arbitrary Llama checkpoints, other K-quant mixtures, JevEmbed Qwen2/Qwen3, or event JEV files. Initial input limit: 512 prompt tokens and 32768 UTF-8 bytes. No silent truncation, generation, persistent KV cache or external inference backend.

All quantized matrices use Q8_0. For the v4 Q4_K_M checkpoint install `Maomi.LLM.Runtime.Jev.JevOS.Q4` and use `Maomi.LLM.Runtime.Models.Jev.JevOS.Q4`. Verify the asset against `JevOsRuntime.ModelSha256` separately for checkpoint identity.

Use only qualified results recorded with the exact checkpoint and runtime build. Third-party protocol/tokenizer notices are packaged under `Notices/`.

Choose and Score compare token IDs after tokenization. The first candidate records up to 451 common tokens of per-layer keys and values within the operation state budget. Later candidates compute the remaining suffix with absolute positions. The operation clears this storage on completion, failure or cancellation. No prefix crosses requests. The last block computes only the query and feed-forward row needed by the binary head.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev.JevOS;

var loader = new ModelLoader(JevOsRuntime.CreateEngineOptions(),
    adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(@"models\jevos-v4\jevos-v4-q8_0.gguf");
using var session = model.CreateJevOsSession();
Console.WriteLine(session.Run("My parcel has not arrived.", "Is this about delivery?").YesProbability);
```

For task execution, share a bounded Core runtime across sessions:

```csharp
await using var runtime = model.CreateInferenceRuntime(new()
{
    WorkerCount = 2, MaxQueuedTasks = 8, MaxSessions = 4
});
await using var tasks = model.CreateJevOsInferenceSession(runtime);
var task = tasks.Submit(JevOsRequest.Choose("Hello.", "Classify the text.",
    new[] { "greeting", "farewell" }),
    new() { RequestId = "request-1", Timeout = TimeSpan.FromSeconds(30) });
var completed = await task.Completion;
if (completed.Status == Maomi.LLM.Runtime.Inference.InferenceTaskStatus.Completed)
    Console.WriteLine(completed.Output!.Choice!.BestIndex);
```

`JevOsRequest` also provides `Run`, `RunPrompt`, `RunTokens`, `TokenizePrompt` and `Score`. Token spans and mutable candidate lists are snapshotted within fixed bounds; retained UTF-16/object/ID storage counts against Core input admission. Choose/Score are one operation each, yielding between binary forwards without nested tasks. Outputs and diagnostics own their data.

The original six synchronous methods keep their call signatures and run the same program. `CreateJevOsSession()` owns one private Core runtime; `CreateJevOsSession(runtime)` shares a caller-owned runtime. Dispose drains active work and leaves the shared CPU scheduler owned by the host. The facade now implements `IDisposable`/`IAsyncDisposable` directly instead of deriving from legacy `ModelSession`, avoiding a second lease/workspace/session gate. Idle sessions are lightweight; workspace budget failures may occur on tasks. Tokenize requests zero workspace. Forward scratch is bounded by the prompt length. The final measured Core reuses idle worker scratch during automatic admission maintenance; explicit trimming or runtime disposal returns it. See the migration report（本地资料） for compatibility details, measured overhead and Core improvement requests.

[Protocol and limits](../../docs/models/jevos-v4-reference.md) · Qualification and measured performance（本地资料） · [Dedicated benchmark](../../benchmarks/Maomi.LLM.JevOS.Benchmarks/README.md).
