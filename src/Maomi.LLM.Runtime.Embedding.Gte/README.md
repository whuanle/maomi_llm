# Maomi.LLM.Runtime.Embedding.Gte

Pure C# CPU GTE small through Core Inference tasks. Direct dependency: `Maomi.LLM.Runtime.Embedding.Bert`; Core and BCL-only Embedding contracts are transitive. No Python/ONNX/GPU inference backend or model weights are packaged.

- `gte-small`: native F16 source weights, 12 layers, 384 dimensions, 12 heads.

Uses mean pooling + L2 normalization and a 512-total-token limit. Raw/Query/Passage all use unprefixed symmetric text. Matrix, embedding, bias and layer-norm source weights decode to F32 for computation. This is not native FP16 GEMM; original F16 weight storage remains mapped without a full-model conversion.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Gte;

var loader = new ModelLoader(new() { MaxControlledBytes = 512L * 1024 * 1024 },
    adapters: new ModelAdapterRegistry(GteEmbeddingRuntime.Adapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(modelDirectory);
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1 });
await using var session = runtime.CreateGteEmbeddingSession(model,
    new BertEmbeddingOptions { Role = EmbeddingTextRole.Query });
var task = session.Submit("How do cats sleep?");
var result = await task.Completion;
```

Check result.Status/Error before using Output. Synchronous compatibility: `model.CreateGteEmbeddingSession(options).Run(text)` owns a bounded Core runtime; dispose it to join its worker. Shared-runtime sessions support TaskId, Busy, cancellation, timeout and immutable owned snapshots. There is no persistent KV. Role rendering occurs inside CPU/task admission, and input size is checked before allocating a prefixed copy. Strict truncation uses `RejectTruncation=true`.

Only frozen config/tokenizer/vocabulary and validated native name/shape/dtype profiles in `Definitions` are registered. Full learned-weight SHA256 is checked during acquisition/qualification; production Load does not hash all learned bytes each time. Unknown variants and dtype/container changes fail closed. Core registry currently accepts one adapter per source model_type; mixed BERT families use separate ModelLoaders sharing a MemoryBudget and InferenceRuntime.

The standalone public consumer validates original Transformers vectors, token IDs, every-layer hidden samples, complete small-corpus retrieval rankings, resource refusal/recovery, mixed-family concurrency and final cleanup. See the checkout report `docs/benchmarks/small-embedding-families-2026-12-09.md` for exact revisions, actual JIT/Windows AOT/NuGet results, latency/allocation samples and scope. BERT-family support is not universal model or general-graph qualification. Upstream model cards declare MIT; see THIRD-PARTY-NOTICES.md.
