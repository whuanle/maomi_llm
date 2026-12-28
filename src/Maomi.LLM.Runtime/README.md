# Maomi.LLM.Runtime

Business-neutral GGUF and single-file safetensors inspection, bounded memory, synchronous execution and generic CPU math.

`new ModelLoader()` has an empty adapter registry. Add a task module and explicitly register its `Runtime.Adapter` to execute a model.

## Optional read-ahead for full-file SHA-256 verification

To trade additional CPU time for lower load latency on Windows and Linux, set `EnableModelReadAhead` on the loader. It defaults to false. This example uses a trusted SHA-256 value supplied by the host and the same open handle throughout verification.

```csharp
using Maomi.LLM.Runtime;

static void CheckModel(string path, string trustedSha256)
{
    var loader = new ModelLoader(new EngineOptions
    {
        MaxCpuConcurrency = 2,
        EnableModelReadAhead = true,
        ExpectedModelSha256 = trustedSha256
    });
    using var scheduler = loader.CpuScheduler;
    using var file = File.OpenRead(path);
    loader.VerifyModelIntegrity(file);
}
```

For inference, set the option on your existing loader. `Load` already checks a configured `ExpectedModelSha256` on its own handle. Calling the example first would duplicate that work. Adapters that require a full-file digest during validation also benefit during `Load` and `Inspect`. This option does not request verification by itself. Companion-file checks, image copies and separately mapped INT8 files retain their own paths.

For files of at least 32 MiB on Windows or Linux with multiple logical processors and `MaxCpuConcurrency >= 2`, the caller reads ahead while one temporary worker updates the original SHA-256 in file order. This worker runs outside the inference scheduler. One verification per loaded Runtime assembly can use the worker at a time. Other callers use serial verification without waiting. The original 256 KiB buffer is split into two halves. Choose serial verification on CPU-constrained hosts. See [Windows measurements](../../benchmarks/Embedding.Cpu/round18/README.md).

`InferenceContext.Kernels` exposes the loaded model's CPU dispatch during a step. Family packages can select local implementations using its `Mode`. The former `Maomi.LLM.Runtime.Kernels.Scalar.NchwKernels` API moved out of Core. Call `CpuKernelDispatch.Conv2D` for NCHW convolution. The Paddle adapter owns preprocessing, pooling, resize and decoding. `TensorGraph.Compile` validates static slot dependencies and plans view lifetimes. `PackedLinear` provides reusable read-only weight panels and streaming Top1. See the [execution design](../../docs/runtime-ocr-cpu-architecture.md). Rebuild existing OCR consumers against matching package versions.

`Maomi.LLM.Runtime.Inference` adds budgeted, bounded asynchronous sessions/tasks over the shared CPU scheduler. Programs execute synchronous cooperative steps with scoped tensor/constants/scratch access. `Maomi.LLM.Runtime.State` provides independent transactional KV blocks. The core owns task IDs, single-session writers, cancellation/timeout cleanup, bounded events and cache commits. Existing synchronous model sessions remain supported; this is not an automatic model graph interpreter.

[Session/task/KV contract](../../docs/runtime-sessions-tasks-kv.md).

[Extension contract](../../docs/runtime-modules.md).

[Native safetensors loading](../../docs/models/safetensors.md): content detection, bounded tensor directory validation, original-file mapping and explicit config/model_type adapter dispatch. Native MiniLM F32 execution belongs to `Maomi.LLM.Runtime.Embedding.MiniLM`. Reading other tensor dtypes/architectures does not enable their computation; sharded safetensors are explicitly unsupported.

Community decision integration adds virtual per-input workspace/operation-state declarations, validation and budget admission before operation construction, bounded failure compatibility metadata, reusable Core-owned task arenas, SegmentAttention, BF16 tiled projection, and optional ExpectedModelSha256 verification on the loading file handle. The State KV protocol remains separate. See docs/models/community-decision-integration-2026-12-09.md; these primitives do not constitute a complete graph executor.

`CpuKernelOptions.AllowFp32Accumulation` defaults to false. On AVX2/FMA, supported kernels can opt into single-precision accumulation and activation arithmetic. Adapters inspect the prepared policy through `ModelValidationContext.Kernels` before charging packed filters. `PackedConvolution` accepts OIHW weights and runs a bounded set of channels-last geometries. Use `CpuKernelDispatch.UsesFp32Fma` to check the selected path. Scores may differ from strict accumulation.

The optional Maomi.LLM.Runtime.Onnx package adds LoadOnnx to ModelLoader for a bounded single-input FP32 graph subset. It uses the same memory and compute budgets. MappedLinear and CpuWeightTiles provide shared mapped projections and weight decoding for model modules. Upgrade the module packages and Core together.
