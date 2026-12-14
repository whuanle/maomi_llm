# Maomi.LLM.Runtime.Jev.JevOS.V5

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

The CLI accepts the following decision input with either JevOS profile.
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

The AVX2/FMA projection computes three token rows and four columns at once. The 4608-wide down projection reuses slices of 768 values while retaining all eight accumulation lanes. FFN workers consume 16 up columns at a time directly in their own gate slice. AVX2 attention groups four keys after prefix transfer, with independent FP64 dot products and a causal limit per query. Short queries retain the original attention path. See the v4 measurements and v5 checks（本地资料）.

Use `JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = 4 }` to let the session factories use spare CPU permits for large AVX2 Q8_0 projections. Each projection uses at most four threads including the caller. The default budget of one and the standalone `JevOsInferenceProgram(kernels)` constructor keep serial execution.

Separate closed **JevOS v5 Q8_0** CPU module. This package does not change the v4 package's accepted models. It uses the same canonical C# tokenizer, numerical forward and Core InferenceProgram implementation in an isolated `Maomi.LLM.Runtime.Models.Jev.JevOS.V5` namespace; build-time generation changes only the namespace, exact version discriminator, version diagnostic text and fixed release asset SHA. No dynamic code loading, legacy sessions per task or external runtime backend.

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

Synchronous `CreateJevOsSession()` and the six existing method shapes are available in this namespace too; they use the same Core task path. Explicitly register the selected adapter. Core currently admits one adapter per source architecture in a registry, so use separate explicit loaders for v4 and v5; do not register both as `llama` in the same registry.

Qualification, source-generation manifests, model/Core/package hashes, limitations and shared-load measurements are recorded in `docs/models/community-decision-models-2026-12-09.md`. A successful compile alone is not model qualification. Third-party notices from the canonical tokenizer/protocol accompany this package.

Central integration now registers this module, pins the exact matching Core release, and exposes explicit-profile CLI tasks. Tokenize declares zero workspace and at least 2 MiB input-dependent bounded state; forward retains its bounded scratch. Submission can reject budget before operation construction. See docs/models/community-decision-integration-2026-12-09.md for current package and binary qualification; earlier alpha.1 reports remain historical.
