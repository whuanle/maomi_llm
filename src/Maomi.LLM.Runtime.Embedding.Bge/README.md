# Maomi.LLM.Runtime.Embedding.Bge

## BGE-small-en-v1.5 with Maomi.LLM.Runtime.Onnx

Install the same version of both packages. The BGE package owns text processing and CLS pooling. The separate ONNX package executes the graph. This example uses only `vocab.txt` and `onnx/model.onnx` from [BAAI/bge-small-en-v1.5 at the tested revision](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a). No Safetensors weights or Python runtime are needed.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Onnx;

var loader = new ModelLoader(new()
{
    MaxControlledBytes = 384L << 20,
    ExpectedModelSha256 = "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    CpuKernels = new() { AllowFp32Accumulation = true }
});
using var cpu = loader.CpuScheduler;
using var processor = new BgeTextProcessor("bge-small-en-v1.5", File.ReadAllBytes("vocab.txt"));
using var model = loader.LoadOnnxTokens("onnx/model.onnx");
const int length = 32;
using var session = model.CreatePackedSession(1, length);
long[] ids = new long[length], mask = new long[length], types = new long[length];
OnnxTokenInput[] inputs = [
    new("input_ids", ids), new("attention_mask", mask), new("token_type_ids", types)
];
float[] hidden = new float[session.Output.Elements];
float[] vector = new float[processor.Dimensions];
processor.Prepare("How do I reset my password?", EmbeddingTextRole.Query, ids, mask, types);
session.Run(inputs, hidden);
processor.Pool(hidden, vector);
```

Use `Passage` for documents and `Query` for retrieval queries. The query prefix is added once by the processor. Do not add it to the supplied text. `Raw` sends the text without a prefix. The three buffers must be distinct and have equal lengths in 2..512. Preparation rejects overflow and fills all padding slots. Choose a longer session if necessary. For batches, pass a separate slice of each input per row and a slice of `length * processor.Dimensions` floats per output to `Pool`. The returned sentence embedding is the L2-normalized first token.

Reuse the processor and vocabulary index across calls. The caller owns their memory and the input and output buffers. The ONNX loader accounts for the model, execution plan, optional shared projection cache and workspace. Use `CreateSession` to avoid the extra cache. The tested ONNX graph is the English variant. The native Chinese profile below has different dimensions.

## Native Safetensors

Pure C# CPU BGE small v1.5 through Core Inference tasks. Direct dependency: `Maomi.LLM.Runtime.Embedding.Bert`; Core and BCL-only Embedding contracts are transitive. No Python/ONNX/GPU inference backend or model weights are packaged.

- `bge-small-en-v1.5`: native F32, 12 layers, 384 dimensions, 12 heads.
- `bge-small-zh-v1.5`: native F32, 4 layers, 512 dimensions, 8 heads; preserves the source's case and accent behavior.

Both use CLS pooling + L2 normalization and a 512-total-token limit. Raw is the default role. Query prepends the official English or Chinese retrieval instruction; Passage stays unprefixed. Literal PAD content remains an active token.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;

var loader = new ModelLoader(new() { MaxControlledBytes = 512L * 1024 * 1024 },
    adapters: new ModelAdapterRegistry(BgeEmbeddingRuntime.Adapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(modelDirectory);
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1 });
await using var session = runtime.CreateBgeEmbeddingSession(model,
    new BertEmbeddingOptions { Role = EmbeddingTextRole.Query });
var task = session.Submit("How do cats sleep?");
var result = await task.Completion;
```

Check result.Status/Error before using Output. Synchronous compatibility: `model.CreateBgeEmbeddingSession(options).Run(text)` owns a bounded Core runtime; dispose it to join its worker. Shared-runtime sessions support TaskId, Busy, cancellation, timeout and immutable owned snapshots. There is no persistent KV. Role rendering occurs inside CPU/task admission, and input size is checked before allocating a prefixed copy. Strict truncation uses `RejectTruncation=true`.

Only frozen config/tokenizer/vocabulary and validated native name/shape/dtype profiles in `Definitions` are registered. Full learned-weight SHA256 is checked during acquisition/qualification; production Load does not hash all learned bytes each time. Unknown variants and dtype/container changes fail closed. Core registry currently accepts one adapter per source model_type; mixed BERT families use separate ModelLoaders sharing a MemoryBudget and InferenceRuntime.

The standalone public consumer validates original Transformers vectors, token IDs, every-layer hidden samples, complete small-corpus retrieval rankings, resource refusal/recovery, mixed-family concurrency and final cleanup. See the checkout report `docs/benchmarks/small-embedding-families-2026-12-09.md` for exact revisions, actual JIT/Windows AOT/NuGet results, latency/allocation samples and scope. BERT-family support is not universal model or general-graph qualification. Upstream model cards declare MIT; see THIRD-PARTY-NOTICES.md.
