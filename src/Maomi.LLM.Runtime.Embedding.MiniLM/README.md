# Maomi.LLM.Runtime.Embedding.MiniLM

The AVX2 Q8_0 projection reads mapped GGUF blocks directly and expands four weight rows at a time. The same scratch space stages the feed-forward activation after projection. See the native CPU measurements（本地资料）.

References only `Maomi.LLM.Runtime` and the BCL-only `Maomi.LLM.Runtime.Embedding` contracts. Namespace: `Maomi.LLM.Runtime.Models.Embedding.MiniLM`.

This package implements the frozen **MiniLM-L6-v2** Maomi GGUF F32/F16/Q8_0 schema, producing normalized 384-dimensional vectors with a 256-token limit. The tokenizer, six transformer layers, weight/schema checks, workspace budget and typed leases are preserved from the former combined Embedding package.

It also loads the original single-file **F32 safetensors** checkpoint directly, with the pinned `config.json`, `tokenizer.json` and `vocab.txt` in the same directory. File and directory entry points are supported without GGUF conversion. Register the same adapter and use the same session API. See [usage, dtype/architecture boundaries](../../docs/models/safetensors.md) and native loading validation（本地资料）.

Register `MiniLmEmbeddingRuntime.Adapter` in the host's `ModelAdapterRegistry`, load the model, and call `CreateMiniLmEmbeddingSession`. The returned `MiniLmEmbeddingSession` implements `IEmbeddingSession`. Set an explicit sufficient `EngineOptions.MaxControlledBytes`; the Core default 64 MiB cannot admit the F32 model plus a session. Core's default registry remains empty.

## Explicit batches

On a host-owned runtime, submit 2 to 8 texts in one task. Results follow input order.

```csharp
await using var batch = runtime.CreateMiniLmBatchSession(model);
var reply = await batch.Submit(new MiniLmBatch(["Fresh apples", "Train to Paris"])).Completion;
if (reply.Status == InferenceTaskStatus.Completed)
    Console.WriteLine(reply.Output![0].Vector.Count);
```

Each sentence has independent positions, attention, mean pooling, normalization and truncation. Whole sentences share a 256-token arena and split across forwards as needed. Rejection or cancellation publishes no partial list. On AVX2, batches and individual inputs of at least eight tokens may use spare CPU permits for projections and GELU. Attention packs private keys within each sentence from 16 tokens and can distribute heads across workers. The per-request ceiling is four workers including the caller. Set `EngineOptions.MaxCpuConcurrency` to one for serial execution. See the single-request and concurrent measurements（本地资料）.

## Individual requests

Production execution now uses Core `InferenceProgram`/`InferenceOperation`, leases, bounded tasks, CPU admission and worker scratch. For concurrent hosts, share one runtime:

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;

var loader = new ModelLoader(new() { MaxControlledBytes = 512L * 1024 * 1024, MaxCpuConcurrency = 2 },
    adapters: new ModelAdapterRegistry(MiniLmEmbeddingRuntime.Adapter));
using var model = loader.Load("minilm-l6-v2-f32.gguf");
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxQueuedTasks = 16 });
await using var session = runtime.CreateMiniLmEmbeddingSession(model);
var task = session.Submit("hello world", new() { RequestId = "request-1", Timeout = TimeSpan.FromSeconds(30) });
var result = await task.Completion;
if (result.Status == InferenceTaskStatus.Completed)
    Console.WriteLine($"{task.TaskId}: {result.Output!.Vector.Count} dimensions");
```

`model.CreateMiniLmEmbeddingSession().Run(text)` remains a synchronous compatibility entry to this same production program, with one owned bounded runtime per facade. Dispose the facade to join its worker. The facade implements `IEmbeddingSession` and `IAsyncDisposable`; it no longer derives from legacy `ModelSession`. Close requests cancellation and joins active work. Blocking `Run` from the shared scheduler's compute callback is rejected to avoid waiting on its own permit. Core tasks return structured errors; the facade preserves cancellation tokens and EngineError codes, and maps other program errors to `InvalidOperationException`.

MiniLM has no cross-request KV. The convenience runtime extension rejects a KV layout. Computation is one cooperative synchronous step using the preserved numerical loop; the general graph executor remains future work. See the production migration, verification and performance record（本地资料）.

[Loading compatibility and public API benchmarks](../../benchmarks/Maomi.LLM.Embedding.Benchmarks/README.md) pin the weight hashes and distinguish supported MiniLM GGUF profiles from unsupported Qwen source checkpoints. [Frozen quality gates](../../docs/models/embedding-reference.md) and prior measured report（本地资料） retain their original scope. This package introduces no additional model architecture or timing claim.

## Optional FP32 acceleration

`MiniLmEmbeddingRuntime.LoadPacked(path)` selects AVX2/FMA projection panels, FP32 attention, SIMD GELU and double-precision SIMD normalization on supported CPUs. For a host-owned runtime, use `MiniLmEmbeddingRuntime.PackedAdapter` together with `CpuKernels = new() { AllowFp32Accumulation = true }`. Keep the existing session and batch calls above. `Adapter` and `Load` preserve the original path.

The packed adapter reserves an additional 40.75 MiB per loaded model. Projection weights expand once on first use, including Q8_0 and F16 matrices, and all sessions share the resulting FP32 panels. The source precision and index metadata remain important. Packed and original arithmetic can differ in the last digits. Compare the same source model, role and precision before reusing stored embeddings. With FMA or FP32 accumulation disabled, the packed adapter retains the reservation but skips panel construction.
