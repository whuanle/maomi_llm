# Maomi.LLM.Runtime.Embedding.JevEmbed

Use `JevEmbedRuntime.Load("models/jevembed-qwen3-0.6b/model.safetensors")` or the corresponding `jevembed-kalm-mini` file. Keep the original `config.json` and `tokenizer.json` next to the weights. The adapter verifies the pinned files and computes rotary tables in C#.

With `EngineOptions.MaxCpuConcurrency = 4`, large AVX2 FP32 projections and packed attention heads can use up to four CPU permits including the caller. The default budget of one keeps serial execution. Each exclusive session reuses its own dispatchers.

The final Qwen3 block projects only the last query when no layer trace is requested. It applies the rotary position of that token and attends to every key and value. A diagnostic trace retains the full sequence. KaLM always computes all positions for mean pooling. On AVX2 with FMA the one-row projection processes eight outputs together in the same accumulation order.

Pure C# CPU implementation of the two pinned F32 JevEmbed profiles, KaLM mini custom Qwen2 (896 dimensions, noncausal mean pooling) and Qwen3 0.6B (1024 dimensions, causal last pooling). Dependencies are Maomi.LLM.Runtime and the BCL-only Maomi.LLM.Runtime.Embedding contracts.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

var loader = new ModelLoader(new EngineOptions { MaxControlledBytes = 4L * 1024 * 1024 * 1024 },
    adapters: new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Adapter, JevEmbedRuntime.Qwen3Adapter));
using var model = loader.Load("jevembed-f32.gguf");
using var session = model.CreateJevEmbedSession();
var owned = session.Run("hello world");
var answers = session.RunBatch(["refund policy", "track a parcel", "delivery cost", "return address"]);
```

`RunBatch` accepts one to eight independent texts. Start with four short queries when they are already available. The session shares projection work and keeps positions, attention, truncation and pooling separate. The returned vectors follow input order and remain valid after later calls. A failed or cancelled call returns no partial results. The same session cannot run overlapping calls. Long documents can occupy multiple internal groups and delay every result in a batch. Prefer separate sessions with `Run` for concurrent indexing.

The host explicitly registers adapters. Core's default registry stays empty. The adapters accept the two pinned original Safetensors checkpoints and their F32 GGUF exports. Other Qwen checkpoints, F16 and quantized weights are unsupported. No model downloads or inference frameworks run in this package. Adapter existence and successful compilation alone are not model, package or platform qualification; independent frozen-reference tests report qualification separately.

Input is validated as Unicode, stripped using Python's explicit outer whitespace set, and ordinary spans are NFC-normalized. Added tokens match the original text before NFC. Frozen Oniguruma scalar L/N tables, the seven Qwen split alternatives, UTF-8 byte-level BPE and EOS 151643 are used. Both content EOS literals and the appended EOS stay active. No named query prompt or instruction template is added. Callers explicitly render any desired instruction. This package exposes embeddings, with profile pooling and two L2 normalizations; JevEmbed decision/scoring APIs are separate work.

Each original input and the combined normalized ordinary spans have a 65,536 UTF-8 byte bound. Malformed UTF-16, including a truncated-away tail, is rejected. The 1024 total-token limit reserves one appended EOS: 1023 content tokens are exact; more content truncates to the first 1023 unless `EmbeddingSessionOptions.RejectTruncation` rejects it. Sessions are single-operation, synchronous, stateless, unpadded and have no KV cache. Owned immutable results survive subsequent calls and disposal.

Validation pins closed metadata, compact config digest, names/count/shapes/encodings, tokenizer bytes and exported RoPE constants. For the original Safetensors profile the loader verifies the file SHA-256. For GGUF the source weight/config hashes describe provenance and the loader hashes small constant tensors incrementally with 64 KiB scratch before mapping. Resident admission reserves an explicit 256 MiB constant/temporary allowance for JSON/vocabulary/merge construction. Each session reserves one maximum-shape arena plus 16 MiB for tokenization and session data. These are controlled accounting policies. Process RSS also includes memory outside those reservations. The default Core 64 MiB budget correctly rejects these large models.

GEMM uses the loaded Core dispatch (scalar or AVX2, with the configured FMA policy). By default on AVX2, inputs with at least 12 tokens use packed, head-major GQA. Four independent FP64 dots share a vector and retain their original dimension order. Shorter inputs use the dense head path.

Setting `EngineOptions.CpuKernels.AllowFp32Accumulation = true` opts into FP32 grouped-query attention on AVX2 with FMA for inputs of at least 32 tokens. A tile contains up to six query rows and works on 16 keys at a time. Each KV head shares its packed rows across its group of queries. KaLM attends bidirectionally. Qwen3 masks each row at its absolute position, including the single final query. The kernel reuses the session arena and needs at most 32 KiB of additional worker-local stack for scores and a partial key panel. The output can differ slightly from the default FP64 reduction. Both paths retain the same tokenizer, positions and pooling.

With the same AVX2/FMA opt-in, projections with at least 128 rows transpose a local strip of up to 512 inputs by 16 outputs and reuse it across token rows. KaLM uses this for the FFN down projection. Qwen3 uses it for the attention output, gate and FFN down projections. The up projection retains its original dot-product order and evaluates gated SiLU in eight lanes. Qwen3 retains the original reduction order for query, key and value projections and for its entire final block, including during tracing. Each tiled projection worker uses a 32 KiB stack buffer with up to 60 bytes of alignment padding. When two to five rows remain after a full six-row tile, the worker uses a further 384 bytes to compute an overlapping tile and copies back only the unfinished rows. Model constants and the session arena are unchanged. Changing the accumulation order can affect low-order bits of embeddings. Verify retrieval with existing vectors before migrating an index.

For FFN down projections with at least 640 rows and at least 32 output columns assigned to a worker, that worker reuses a 384-row by 512-input block across 16-column panels. This keeps the active input block within 768 KiB without copying the input or changing the order of accumulation. Workers assigned a single panel keep the original traversal.

The up projection folds into the gate in bounded worker-local tiles. Qwen3 computes only the pooled position after the final attention merge unless a full diagnostic trace is requested. RMS reduction accumulates F32 squares in double and rounds the mean to F32; split-half RoPE uses generated tables for upstream models and the embedded tables for GGUF, and gating/pooling use model-local helpers. No full time-by-time attention matrix is retained. Arithmetic and numerical gates must be recorded for the actual binaries and host ISA. See THIRD-PARTY-NOTICES.md for upstream model/implementation attribution.

## Optional INT8 feed-forward projections for document indexing

Use .NET 10 or later with AVX2, FMA, AVX-VNNI and FP32 accumulation enabled. The explicit adapters reject unsupported configurations with `UnsupportedInstructionSet`. Register one adapter per architecture. `JevEmbedRuntime.Load`, `Adapters` and the ordinary Qwen adapters retain their existing arithmetic.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

var loader = new ModelLoader(new EngineOptions
{
    MaxControlledBytes = 4L << 30,
    MaxCpuConcurrency = 4,
    CpuKernels = new() { AllowFp32Accumulation = true }
}, adapters: new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Int8Adapter, JevEmbedRuntime.Qwen3Int8Adapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load("models/jevembed-kalm-mini/model.safetensors");
string profile = model.Descriptor.ValidatedProfile!.ProfileName!;
using var session = model.CreateJevEmbedSession();
var embedding = session.Run(File.ReadAllText("passage.txt"));
```

Both original F32 formats work. Loading reserves the full budget but defers packing until the first input of at least 128 tokens. Short-only workloads avoid allocating the packed matrices. The first qualifying request pays the packing cost. Concurrent sessions can prepare different matrices, and cancelled requests leave completed matrices available for reuse. For predictable latency, warm up with a representative long passage on the same loaded model before serving requests.

The original F32 weights remain available. Budget about 309 MiB more for KaLM and 251 MiB for Qwen3 per model, plus 5.05 MiB and 3.19 MiB respectively per session. Once prepared, the matrices remain shared until the model and all leases are released. See the [first-document and memory measurements](../../benchmarks/Embedding.Cpu/round15/README.md).

At 128 tokens including EOS, gate, up and down projections start using groupwise INT8 weights and activations with FP32 scales. Attention and the final Qwen3 layer keep their FP32 path. Short queries keep the same output as the corresponding FP32 adapter with the same kernel settings. Batch grouping preserves the per-input threshold.

Keep separate indexes and include the validated profile name (suffix `.ffn-int8-128.v1`), model identity and kernel settings in the index key. GGUF metadata can make `Descriptor.Profile` identical for both modes. Re-embed documents and check ranking quality before switching. See the [paired measurements and retrieval evaluation](../../benchmarks/Embedding.Cpu/round14/README.md).

### Share prepacked INT8 weights between workers

For a long-running document service, export once during deployment. The model in the preceding example must be open with its ordinary INT8 adapter. Run the export before creating sessions if the session budget is tight.

```csharp
Directory.CreateDirectory("weights");
JevEmbedRuntime.ExportInt8Weights(model, "weights/kalm.int8");
```

Each worker can then open the same read-only file. Use the same namespaces as above.

```csharp
var adapter = JevEmbedRuntime.CreateQwen2Int8Adapter("weights/kalm.int8");
var loader = new ModelLoader(new EngineOptions
{
    MaxControlledBytes = 4L << 30,
    MaxCpuConcurrency = 4,
    CpuKernels = new() { AllowFp32Accumulation = true }
}, adapters: new ModelAdapterRegistry(adapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load("models/jevembed-kalm-mini/model.safetensors");
using var session = model.CreateJevEmbedSession();
var embedding = session.Run(File.ReadAllText("passage.txt"));
```

For Qwen3 export with `Qwen3Int8Adapter`, then register `CreateQwen3Int8Adapter` with its own file. The same hardware, memory budget, token threshold and INT8 profile apply. With identical source weights and kernel settings, a switch between on-demand and mapped INT8 preserves the INT8 index.

Export reserves one session and a CPU permit, reuses one matrix, verifies the packed digest and publishes a new file in the destination directory. It never overwrites an existing file. Allow 308.6 MiB for KaLM or 250.6 MiB for Qwen3. Keep the original F32 model and its companions. Use the pinned Safetensors or byte-identical frozen GGUF export. A successful FFN export alone does not validate all GGUF tensors.

Loading checks the entire model and the packed file against pinned SHA-256 digests. Missing, corrupt or mismatched files fail the load. No cache is created automatically. Keep both files immutable until every worker and session has closed them, especially on systems with advisory file locks. Deploy updates under new paths.

Mapping reduces private memory and avoids packing on the first long request. Full validation adds load time even for short queries, and mapped pages still count toward the working set. Prefer on-demand packing for short-only or short-lived workers. See the [four-core and two-process measurements](../../benchmarks/Embedding.Cpu/round16/README.md).

## Tokenizer startup

After the existing SHA-256 checks and resident admission, loading reads the pinned tokenizer JSON with a forward-only UTF-8 reader. Vocabulary entries temporarily reference byte ranges in the source. The reader checks sequential IDs and each merge result against the corresponding vocabulary entry. The two supported exports use the same JSON spelling for a token in both tables. These assumptions are specific to the pinned files. The tokenizer retains numeric merge rules and the small added-token table after loading.

On the measured Windows host, the change reduced managed allocations during model loading by about 36 MiB per load. The admission budget is unchanged. See the [startup and first-document results](../../benchmarks/Embedding.Cpu/round17/README.md).

## Long document projections

The INT8 feed-forward kernel reuses each weight panel across six rows. At 512 rows and above, the INT8 down projection and selected FP32 FMA projections process the input in blocks to improve cache locality. Adapter selection, quantization and the packed file format are unchanged. See the [four-core measurements and short-query results](../../benchmarks/Embedding.Cpu/round19/README.md).

## Short query attention

On AVX2, inputs with 4 to 11 tokens now use the same four-key packing as longer queries. The attention worker threshold remains 12 queries. Each text in a batch uses its own token count for attention. This requires no new configuration or model files. See the [short-query and end-to-end results](../../benchmarks/Embedding.Cpu/round20/README.md).

## Validation

Measured family migration and validation（本地资料） records independent short/1024-token gates, Windows JIT/native and ordinary NuGet consumers. [Dedicated public API benchmark](../../benchmarks/Maomi.LLM.JevEmbed.Benchmarks/README.md) provides finite workloads and raw timing/allocation reports. Model data/export instructions are in [JEVEMBED-OFFLINE.md](../../tools/model-export/JEVEMBED-OFFLINE.md).
