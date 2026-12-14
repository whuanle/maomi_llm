# Maomi.LLM.Runtime

Business-neutral GGUF and single-file safetensors inspection, bounded memory, synchronous execution and generic CPU math.

`new ModelLoader()` has an empty adapter registry. Add a task module and explicitly register its `Runtime.Adapter` to execute a model.

`InferenceContext.Kernels` exposes the loaded model's CPU dispatch during a step. Family packages can select local implementations using its `Mode`. The former `Maomi.LLM.Runtime.Kernels.Scalar.NchwKernels` API moved out of Core. Call `CpuKernelDispatch.Conv2D` for NCHW convolution. The Paddle adapter owns preprocessing, pooling, resize and decoding. `TensorGraph.Compile` validates static slot dependencies and plans view lifetimes. `PackedLinear` provides reusable read-only weight panels and streaming Top1. See the [execution design](../../docs/runtime-ocr-cpu-architecture.md). Rebuild existing OCR consumers against matching package versions.

`Maomi.LLM.Runtime.Inference` adds budgeted, bounded asynchronous sessions/tasks over the shared CPU scheduler. Programs execute synchronous cooperative steps with scoped tensor/constants/scratch access. `Maomi.LLM.Runtime.State` provides independent transactional KV blocks. The core owns task IDs, single-session writers, cancellation/timeout cleanup, bounded events and cache commits. Existing synchronous model sessions remain supported; this is not an automatic model graph interpreter.

[Session/task/KV contract](../../docs/runtime-sessions-tasks-kv.md).

[Extension contract](../../docs/runtime-modules.md).

[Native safetensors loading](../../docs/models/safetensors.md): content detection, bounded tensor directory validation, original-file mapping and explicit config/model_type adapter dispatch. Native MiniLM F32 execution belongs to `Maomi.LLM.Runtime.Embedding.MiniLM`. Reading other tensor dtypes/architectures does not enable their computation; sharded safetensors are explicitly unsupported.

Community decision integration adds virtual per-input workspace/operation-state declarations, validation and budget admission before operation construction, bounded failure compatibility metadata, reusable Core-owned task arenas, SegmentAttention, BF16 tiled projection, and optional ExpectedModelSha256 verification on the loading file handle. The State KV protocol remains separate. See docs/models/community-decision-integration-2026-12-09.md; these primitives do not constitute a complete graph executor.

`CpuKernelOptions.AllowFp32Accumulation` defaults to false. On AVX2/FMA, supported kernels can opt into single-precision accumulation and activation arithmetic. Adapters inspect the prepared policy through `ModelValidationContext.Kernels` before charging packed filters. `PackedConvolution` accepts OIHW weights and runs a bounded set of channels-last geometries. Use `CpuKernelDispatch.UsesFp32Fma` to check the selected path. Scores may differ from strict accumulation.

The optional Maomi.LLM.Runtime.Onnx package adds LoadOnnx to ModelLoader for a bounded single-input FP32 graph subset. It uses the same memory and compute budgets. MappedLinear and CpuWeightTiles provide shared mapped projections and weight decoding for model modules. Upgrade the module packages and Core together.
