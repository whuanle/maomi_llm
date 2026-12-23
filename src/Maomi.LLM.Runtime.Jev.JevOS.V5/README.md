# Maomi.LLM.Runtime.Jev.JevOS.V5

## INT8 activations and optional weight prepacking

Use the original Q8_0 GGUF on .NET 10 or later with AVX2, FMA and AVX-VNNI. The model validates the CPU policy before packing. `Load` uses floating-point activations. The following entry point selects approximate INT8 activations.

```csharp
using Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

using var model = JevOsRuntime.LoadWithInt8Activations(
    @"models\jevos-v5\jevos-v5-q8_0.gguf", prepackWeights: true);
var result = model.Run("The train is late.", "Is the train on time?");
```

Omit `prepackWeights` to pack each panel on demand. In long-lived services, setting it to `true` builds 472.5 MiB of immutable panels once per loaded model. The loader reserves these bytes plus 16 KiB of overhead before building the panels. All sessions on that model share the same panels. When using `ModelLoader`, select one adapter at load time (`Int8Adapter` or `PackedInt8Adapter`) and use the usual session factory. The CLI uses on-demand packing with `--profile jevos-v5 --int8-activations true`.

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
512 total tokens per forward. Each group shares Q8_0 projection panels, with
separate RoPE positions and attention boundaries. A larger total is split
between prompts. All answers commit together. No prompt data is retained
across calls. Choose and Score retain their existing prefix reuse policy.

The CLI accepts the following decision input with the `jevos-v5` profile.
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

This package owns the JevOS v5 Q8_0 tokenizer, model validation, forward pass, attention and projection kernels. Each projection decodes Q8_0 directly.

The GitHub `feder-cr/jev` release `jevos-v5` Q8_0 asset is 942872288 bytes, SHA256 `f20f77d2d49c8863fe23a04c1bd237139182bdc97bd2dfc2275f48ad5e4091fa`. Its independent numerical and task-quality qualification is separate from v4, despite the shared architecture. Initial bounds remain 512 prompt tokens / 32768 UTF-8 bytes, no silent truncation or persistent KV.

Choose and Score compare token IDs after tokenization. The first candidate records up to 451 common tokens of per-layer keys and values within the operation state budget. Later candidates compute the remaining suffix with absolute positions. The operation clears this storage on completion, failure or cancellation. No prefix crosses requests. The last block computes only the query and feed-forward row needed by the binary head.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

var loader = new ModelLoader(JevOsRuntime.CreateEngineOptions(),
    adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(@"models\jevos-v5\jevos-v5-q8_0.gguf");
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 4 });
await using var session = model.CreateJevOsInferenceSession(runtime);
var completed = await session.Submit(JevOsRequest.Run("Hello.", "Is this a greeting?")).Completion;
```

Synchronous `CreateJevOsSession()` and the six existing method shapes are available in this namespace too; they use the same Core task path. Explicitly register the selected adapter. Core currently admits one adapter per source architecture in a registry, so use separate explicit loaders for each checkpoint. All three packages use the GGUF architecture `llama`.

Qualification, source-generation manifests, model/Core/package hashes, limitations and shared-load measurements are recorded in `docs/models/community-decision-models-2026-12-09.md`. A successful compile alone is not model qualification. Third-party notices from the canonical tokenizer/protocol accompany this package.
